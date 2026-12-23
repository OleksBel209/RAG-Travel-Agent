import bz2
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mwparserfromhell as mwp
import requests

from core.places import CITIES, COUNTRY
from core.schema import Chunk
from sources.chunking import chunk_wikitext, city_cards

CACHE_VERSION = 3
DUMP_URL = "https://dumps.wikimedia.org/enwikivoyage/latest/enwikivoyage-latest-pages-articles.xml.bz2"
DUMP_PATH = Path("data/enwikivoyage-latest-pages-articles.xml.bz2")
DUMP_STAMP = Path("data/enwikivoyage-latest-pages-articles.xml.bz2.stamp")
GUIDE_CACHE = Path("data/wikivoyage-cache.json")

API = "https://en.wikivoyage.org/w/api.php"
HEADERS = {
    "User-Agent": "cs4701-travel/0.1 (Cornell CS 4701 student project; educational)"
}


def retry_wait(response, attempt):
    header = response.headers.get("Retry-After")
    if header:
        try:
            return max(int(float(header)), 1)
        except ValueError:
            pass
    return 15 * (attempt + 1)


def get(url, params=None, pause=False, headers=None):
    request_headers = dict(HEADERS)
    if headers:
        request_headers.update(headers)
    last_error = None
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, headers=request_headers, timeout=90)
        except requests.RequestException as error:
            last_error = error
            if attempt == 2:
                raise
            wait = 15 * (attempt + 1)
            print(f"[wikivoyage] retry {attempt + 1} in {wait}s ({error.__class__.__name__})", flush=True)
            time.sleep(wait)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            last_error = requests.HTTPError(f"{response.status_code} for {response.url}")
            if attempt == 2:
                raise last_error
            wait = retry_wait(response, attempt)
            print(f"[wikivoyage] retry {attempt + 1} in {wait}s ({response.status_code})", flush=True)
            time.sleep(wait)
            continue
        if params and params.get("action") in {"parse", "query"}:
            body = response.json()
            code = body.get("error", {}).get("code") if isinstance(body, dict) else None
            if code in {"ratelimited", "maxlag"}:
                last_error = RuntimeError(f"{code} for {params.get('page') or params.get('titles')}")
                if attempt == 2:
                    raise last_error
                wait = retry_wait(response, attempt)
                print(f"[wikivoyage] retry {attempt + 1} in {wait}s ({code})", flush=True)
                time.sleep(wait)
                continue
        response.raise_for_status()
        if pause:
            time.sleep(1)
        return response
    raise last_error


def collect_guides():
    path, etag = ensure_dump()
    cached = load_guide_cache(etag)
    if cached is not None:
        return cached
    print(f"[wikivoyage] reading {path}", flush=True)
    pages, redirects = read_dump(path)
    centers = city_centers(pages, redirects)
    print(
        "[wikivoyage] cities: " + ", ".join(city["name"] for city in centers),
        flush=True,
    )
    chunks = []
    seen = set()
    jobs = []
    for city in centers:
        titles = ordered_titles(pages, city)
        if city["prefixes"]:
            found = [
                title
                for title in titles
                if any(title.startswith(prefix) for prefix in city["prefixes"])
            ]
            if not found:
                raise RuntimeError(f"no district pages for {city['name']}")
        for title in titles:
            if title not in seen:
                seen.add(title)
                jobs.append((title, city))
    print(f"[wikivoyage] chunking {len(jobs)} pages from the dump", flush=True)
    for index, (title, city) in enumerate(jobs, start=1):
        print(f"[wikivoyage] {index}/{len(jobs)} {title}", flush=True)
        page_chunks = chunk_wikitext(title, pages[title], city)
        chunks.extend(page_chunks)
        print(f"[wikivoyage] {title}: {len(page_chunks)} chunks", flush=True)
    cards = city_cards(chunks, centers)
    chunks.extend(cards)
    print(
        f"[wikivoyage] {len(chunks)} chunks from {len(seen)} pages, including {len(cards)} city cards",
        flush=True,
    )
    save_guide_cache(etag, chunks, centers)
    return chunks, centers


def ensure_dump():
    DUMP_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("[wikivoyage] checking for a newer English articles dump", flush=True)
    etag, modified, length = remote_dump()
    if dump_is_current(etag, length):
        remember_dump(etag, modified, length)
        print(f"[wikivoyage] dump is current ({modified})", flush=True)
        return DUMP_PATH, etag
    if DUMP_PATH.exists():
        print(f"[wikivoyage] newer dump available ({modified}), downloading", flush=True)
    else:
        print(f"[wikivoyage] dump is not downloaded ({modified}), downloading", flush=True)
    return DUMP_PATH, download_dump(etag, modified, length)


def remote_dump():
    response = requests.head(DUMP_URL, headers=HEADERS, timeout=60, allow_redirects=True)
    response.raise_for_status()
    etag = response.headers.get("ETag")
    modified = response.headers.get("Last-Modified")
    length = int(response.headers.get("Content-Length") or 0)
    if not etag or not length:
        raise RuntimeError("dump server did not identify the file")
    return etag, modified or "unknown date", length


def dump_is_current(etag, length):
    if not DUMP_PATH.exists() or DUMP_PATH.stat().st_size != length:
        return False
    saved = DUMP_STAMP.read_text().splitlines() if DUMP_STAMP.exists() else []
    if not saved:
        return True
    return saved[0] == etag


def remember_dump(etag, modified, length):
    DUMP_STAMP.write_text(f"{etag}\n{modified}\n{length}\n")


def download_dump(etag, modified, length):
    temporary = DUMP_PATH.with_suffix(".part")
    with requests.get(DUMP_URL, headers=HEADERS, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        remote_etag = response.headers.get("ETag") or etag
        remote_modified = response.headers.get("Last-Modified") or modified
        total = int(response.headers.get("Content-Length") or length)
        got = 0
        next_mark = 8 * 1024 * 1024
        with temporary.open("wb") as out:
            for piece in response.iter_content(chunk_size=256 * 1024):
                if not piece:
                    continue
                out.write(piece)
                got += len(piece)
                if got >= next_mark:
                    if total:
                        print(
                            f"[wikivoyage] downloaded {got // (1024 * 1024)}/{total // (1024 * 1024)} MB",
                            flush=True,
                        )
                    else:
                        print(f"[wikivoyage] downloaded {got // (1024 * 1024)} MB", flush=True)
                    next_mark += 8 * 1024 * 1024
    if total and got != total:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"dump download stopped at {got} of {total} bytes")
    temporary.replace(DUMP_PATH)
    remember_dump(remote_etag, remote_modified, DUMP_PATH.stat().st_size)
    print(f"[wikivoyage] saved {DUMP_PATH} ({remote_modified})", flush=True)
    return remote_etag


def load_guide_cache(etag):
    if not GUIDE_CACHE.exists():
        return None
    try:
        payload = json.loads(GUIDE_CACHE.read_text())
    except (OSError, json.JSONDecodeError):
        print("[wikivoyage] saved pages are unreadable, scanning the dump", flush=True)
        return None
    if payload.get("version") != CACHE_VERSION:
        print("[wikivoyage] saved chunks are out of date, scanning the dump", flush=True)
        return None
    try:
        centers = payload["centers"]
        chunks = [Chunk.model_validate(item) for item in payload["chunks"]]
    except (KeyError, ValueError):
        print("[wikivoyage] saved pages are unreadable, scanning the dump", flush=True)
        return None
    names = {center.get("name") for center in centers}
    if payload.get("etag") != etag or names != {city["name"] for city in CITIES} or not chunks:
        return None
    print(
        f"[wikivoyage] dump unchanged, using {len(chunks)} saved chunks",
        flush=True,
    )
    return chunks, centers


def save_guide_cache(etag, chunks, centers):
    payload = {
        "version": CACHE_VERSION,
        "etag": etag,
        "centers": centers,
        "chunks": [chunk.model_dump(exclude_none=True) for chunk in chunks],
    }
    GUIDE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    GUIDE_CACHE.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    print(f"[wikivoyage] saved {len(chunks)} chunks for this dump", flush=True)


def read_dump(path):
    pages = {}
    redirects = {}
    scanned = 0
    root = None
    with bz2.open(path, "rb") as source:
        for event, elem in ET.iterparse(source, events=("start", "end")):
            if root is None:
                root = elem
                continue
            if event != "end" or elem.tag.rsplit("}", 1)[-1] != "page":
                continue
            scanned += 1
            title, namespace, redirect, text = page_fields(elem)
            elem.clear()
            root.clear()
            if namespace != "0" or not title:
                continue
            title = normalize_title(title)
            if redirect:
                redirects[title] = normalize_title(redirect)
            elif city_for(title):
                pages[title] = text
            if scanned % 5000 == 0:
                print(
                    f"[wikivoyage] scanned {scanned} pages, kept {len(pages)}",
                    flush=True,
                )
    print(
        f"[wikivoyage] scanned {scanned} pages, kept {len(pages)} articles, {len(redirects)} redirects",
        flush=True,
    )
    return pages, redirects


def page_fields(elem):
    title = namespace = redirect = None
    text = ""
    for child in elem:
        name = child.tag.rsplit("}", 1)[-1]
        if name == "title":
            title = child.text
        elif name == "ns":
            namespace = child.text
        elif name == "redirect":
            redirect = child.attrib.get("title")
        elif name == "revision":
            for grand in child:
                if grand.tag.rsplit("}", 1)[-1] == "text":
                    text = grand.text or ""
    return title, namespace, redirect, text


def city_centers(pages, redirects):
    centers = []
    for city in CITIES:
        title, text = located_article(city, pages, redirects)
        lat, lon = geo_from(text)
        print(f"[wikivoyage] {city['name']} {title} ({lat:.3f}, {lon:.3f})", flush=True)
        centers.append({**city, "country": city.get("country", COUNTRY), "lat": lat, "lon": lon})
    return centers


def located_article(city, pages, redirects):
    found = False
    seen = set()
    for title in [city["name"], *city["seeds"]]:
        resolved = resolve(title, redirects)
        if resolved in seen:
            continue
        seen.add(resolved)
        text = pages.get(resolved)
        if not text:
            continue
        found = True
        lat, _lon = geo_from(text)
        if lat is not None:
            return resolved, text
    if found:
        raise RuntimeError(f"missing coordinates for {city['name']}")
    raise RuntimeError(f"{city['name']} is not in the dump")


def ordered_titles(pages, city):
    titles = []
    for seed in city["seeds"]:
        if seed in pages and seed not in titles:
            titles.append(seed)
    rest = sorted(
        title
        for title in pages
        if city_for(title) == city["name"] and title not in titles
    )
    return titles + rest


def city_for(title):
    for city in CITIES:
        if title in city["seeds"] or title in city["boroughs"]:
            return city["name"]
        if any(title.startswith(prefix) for prefix in city["prefixes"]):
            return city["name"]
    return None


def resolve(title, redirects):
    seen = set()
    current = normalize_title(title)
    while current in redirects:
        if current in seen:
            raise RuntimeError(f"redirect loop at {title}")
        seen.add(current)
        current = redirects[current]
    return current


def normalize_title(title):
    title = " ".join(title.replace("_", " ").split())
    if not title:
        return title
    return title[0].upper() + title[1:]


def geo_from(wikitext):
    code = mwp.parse(wikitext)
    for template in code.filter_templates():
        if " ".join(str(template.name).split()).lower() != "geo":
            continue
        lat = geo_param(template, "1", "lat", "latitude")
        lon = geo_param(template, "2", "long", "lon", "longitude")
        if lat is not None and lon is not None:
            return lat, lon
    return None, None


def geo_param(template, *names):
    for name in names:
        if not template.has(name, ignore_empty=True):
            continue
        raw = " ".join(str(template.get(name).value).split())
        try:
            return float(raw)
        except ValueError:
            continue
    return None
