import json
from collections import Counter
from html import escape
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from core.places import CITIES, COUNTRY
from core.schema import Chunk
from sources.chunking import TOPICS, ascii_id, labels_for, pack
from sources.wikivoyage import get

CACHE_VERSION = 1
CACHE_PATH = Path("data/tourism-cache.json")
MIN_PROSE = 400
PROMO = (
    "hotel",
    "places to stay",
    "newsletter",
    "from our partners",
    "you might also like",
    "you may also like",
    "what's trending",
    "events this weekend",
    "featured events",
    "plan your trip",
    "nearby towns",
    "what are you looking for",
    "experience houston",
    "citypass",
    "sponsored",
    "wake up in",
    "book your stay",
    "related stories",
    "explore chicago hotels",
    "advance purchase",
    "special offer",
    "limited time",
    "signature experiences",
    "brew pass",
    "space pass",
    "upcoming concerts",
    "dining blog",
    "day trips",
)
SKIP_LINES = {
    "share",
    "download",
    "add to itinerary",
    "been there",
    "book now",
    "read more",
    "back to top of list",
    "sponsored",
    "shop now",
    "login",
    "register",
    "skip navigation",
    "skip to main content",
    "share this post",
    "view neighborhood brochure",
}


def collect_tourism():
    print("[tourism] starting", flush=True)
    cache = load_cache()
    chunks = []
    used = set()
    for city in CITIES:
        pages = city.get("pages") or []
        if not pages:
            raise RuntimeError(f"no tourism pages for {city['name']}")
        print(f"[tourism] {city['board']}: {len(pages)} pages", flush=True)
        city_chunks = []
        for page in pages:
            print(f"[tourism] {page['url']}", flush=True)
            # A broken or unreadable page is skipped with a warning. The other pages still load.
            try:
                html, stamp = fetch_page(page["url"], cache)
                cache[page["url"]] = {"stamp": stamp, "html": html}
                save_cache(cache)
                page_chunks = chunks_from_page(html, page, city, used)
            except RuntimeError as error:
                print(f"[tourism] WARNING skipped {page['url']}: {error}", flush=True)
                continue
            city_chunks.extend(page_chunks)
            print(f"[tourism] {page['name']}: {len(page_chunks)} chunks", flush=True)
        topics = Counter(chunk.topic for chunk in city_chunks)
        topic_text = ", ".join(f"{name} {topics[name]}" for name in TOPICS if topics[name])
        print(
            f"[tourism] {city['name']}: {len(pages)} pages, {len(city_chunks)} chunks ({topic_text})",
            flush=True,
        )
        chunks.extend(city_chunks)
    page_count = sum(len(city.get("pages") or []) for city in CITIES)
    print(f"[tourism] kept {len(chunks)} chunks from {page_count} pages", flush=True)
    return chunks


def load_cache():
    if not CACHE_PATH.exists():
        return {}
    try:
        payload = json.loads(CACHE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        print("[tourism] saved pages are unreadable, fetching again", flush=True)
        return {}
    pages = payload.get("pages")
    if payload.get("version") != CACHE_VERSION or not isinstance(pages, dict):
        print("[tourism] saved pages are out of date, fetching again", flush=True)
        return {}
    print(f"[tourism] {len(pages)} saved pages", flush=True)
    return pages


def save_cache(pages):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": CACHE_VERSION, "pages": pages}
    CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False) + "\n")


def fetch_page(url, cache):
    entry = cache.get(url) if isinstance(cache.get(url), dict) else {}
    html = entry.get("html") or ""
    stamp = entry.get("stamp") or ""
    headers = {}
    if html and stamp.startswith("etag:"):
        headers["If-None-Match"] = stamp[5:]
    elif html and stamp.startswith("modified:"):
        headers["If-Modified-Since"] = stamp[9:]
    try:
        response = get(url, headers=headers or None)
    except Exception as error:
        raise RuntimeError(f"tourism page failed: {url} ({error})") from error
    if response.status_code == 304 and html:
        print(f"[tourism] unchanged {url}", flush=True)
        return html, stamp
    if response.status_code != 200:
        raise RuntimeError(f"tourism page failed: {url} ({response.status_code})")
    etag = response.headers.get("ETag")
    modified = response.headers.get("Last-Modified")
    if etag:
        new_stamp = "etag:" + etag
    elif modified:
        new_stamp = "modified:" + modified
    else:
        new_stamp = ""
    if response.content.startswith(b"%PDF"):
        return pdf_html(response.content, url), new_stamp
    # Without a charset in the header, requests assumes Latin-1 and garbles UTF-8 text (lonelyplanet.com).
    if "charset" not in response.headers.get("Content-Type", "").lower():
        response.encoding = response.apparent_encoding
    return response.text, new_stamp


def pdf_html(data, url):
    """Turn a PDF into a simple page, <main><p>page 1 text</p>...</main>, so the rest of
    this file reads it like any other page. Image-only PDFs have no text and get skipped."""
    try:
        texts = [page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages]
    except PyPdfError as error:
        raise RuntimeError(f"PDF could not be read: {url} ({error})") from error
    paragraphs = "".join(f"<p>{escape(' '.join(text.split()))}</p>" for text in texts if text.strip())
    return f"<main>{paragraphs}</main>"


def chunks_from_page(html, page, city, used):
    url = page["url"]
    kind = page["kind"]
    if kind not in {"city", "district"}:
        raise RuntimeError(f"bad tourism kind for {url}")
    soup = BeautifulSoup(html, "html.parser")
    root = article_root(soup, url)
    sections = page_sections(root)
    prose = prose_length(sections)
    if prose < MIN_PROSE and include_streamed_text(soup, root, url):
        sections = page_sections(root)
        prose = prose_length(sections)
    if prose < MIN_PROSE:
        raise RuntimeError(f"{url} has {prose} characters of prose")
    slug = urlparse(url).path.strip("/").split("/")[-1] or "page"
    id_city = ascii_id(city["name"]) or "city"
    id_slug = ascii_id(slug) or "page"
    price_band = "budget" if "budget" in path_words(url) else None
    counts = {}
    chunks = []
    for heading, paragraphs in sections:
        topic = topic_for(url, kind, heading)
        prefix = f"{city['name']} — {page['name']} — {heading}"
        id_heading = ascii_id(heading) or "section"
        for text in pack(prefix, paragraphs):
            index = counts.get(id_heading, 0)
            counts[id_heading] = index + 1
            chunk_id = unique_id(
                f"tourism:{id_city}#{id_slug}#{id_heading}#{index}",
                used,
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    parent_id=f"wikivoyage:{city['name']}",
                    name=page["name"],
                    destination=city["name"],
                    region=city["region"],
                    country=city.get("country", COUNTRY),
                    entity_type=kind,
                    source="tourism",
                    section=heading,
                    topic=topic,
                    price_band=price_band,
                    source_url=url,
                    text=text,
                )
            )
    if not chunks:
        raise RuntimeError(f"{url} produced no chunks")
    return chunks


def article_root(soup, url):
    for tag in soup.find_all(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    # incredibleindia.gov.in repeats a weather/airport box and "Experiences" link cards on every page.
    for tag in soup.select(".city-map-content, .moreexperiences"):
        tag.decompose()
    # Small forms are search boxes and sign-ups. Some sites (promet-split.hr) wrap the
    # whole page in one big <form>, so big forms stay.
    for form in soup.find_all("form"):
        if len(form.get_text(" ", strip=True)) < MIN_PROSE:
            form.decompose()
    articles = []
    for node in soup.find_all("article"):
        classes = " ".join(node.get("class") or [])
        if "slide" in classes or "placeholder" in classes:
            continue
        text = " ".join(node.get_text(" ", strip=True).split())
        if len(text) >= MIN_PROSE:
            articles.append(node)
    if articles:
        return max(articles, key=lambda node: len(node.get_text()))
    # Some sites (visitabudhabi.ae) mark the main section with role="main" instead of a <main> tag.
    main = soup.find("main") or soup.find(attrs={"role": "main"})
    if main is not None:
        return main
    raise RuntimeError(f"{url} has no article text")


def prose_length(sections):
    return sum(len(paragraph) for _heading, paragraphs in sections for paragraph in paragraphs)


def include_streamed_text(soup, root, url):
    added = 0
    for node in soup.select('[class*="RichText_richTextWrapper"]'):
        if node is root or root in node.parents:
            continue
        text = " ".join(node.get_text(" ", strip=True).split())
        if len(text) < 30:
            continue
        root.append(node.extract())
        added += 1
    if added:
        print(f"[tourism] pulled {added} streamed sections into {url}", flush=True)
    return added > 0


def page_sections(root):
    blocks = []
    for element in root.find_all(["h2", "h3", "p", "li", "tr"]):
        if element.find_parent(["h2", "h3", "p", "li", "tr"]):
            continue
        if element.name == "tr":
            # Each table row becomes one line, e.g. "Single ticket | 1.60 EUR".
            # Rows skip skip_line(): price and timetable rows are short but useful.
            cells = (" ".join(cell.get_text(" ", strip=True).split()) for cell in element.find_all(["th", "td"]))
            row = " | ".join(cell for cell in cells if cell)
            if row:
                blocks.append(("text", row))
            continue
        text = " ".join(element.get_text(" ", strip=True).split())
        if not text:
            continue
        if element.name in {"h2", "h3"}:
            heading = clean_heading(text)
            if heading:
                blocks.append(("heading", heading))
            continue
        if skip_line(text):
            continue
        blocks.append(("text", text))
    sections = []
    heading = "Overview"
    paragraphs = []

    def flush():
        if paragraphs and not promo_heading(heading):
            sections.append((heading, list(paragraphs)))

    for kind, text in blocks:
        if kind == "heading":
            flush()
            heading = text
            paragraphs = []
        else:
            paragraphs.append(text)
    flush()
    return sections


def topic_for(url, kind, heading):
    mapped, _band = labels_for([heading])
    if mapped not in {"other", "overview"}:
        return mapped
    blob = path_blob(url)
    words = set(blob.split())
    if words & {"weather", "climate"}:
        return "climate"
    if "getting around" in blob or "public transit" in blob or "l train" in blob or words & {"transit", "metro"}:
        return "transit"
    if words & {"restaurant", "restaurants", "eat", "dining", "food"} or "cheap eats" in blob:
        return "food"
    if words & {"hike", "hikes", "hiking"}:
        return "activities"
    if blob.endswith("things to do") or blob.endswith("attractions") or blob.endswith("museums"):
        return "activities"
    if kind == "district":
        return "overview"
    if "things to do" in blob or "bucket list" in blob or "budget" in words:
        return "activities"
    if words & {"about", "history", "neighborhood", "neighborhoods"}:
        return "overview"
    return "other"


def path_blob(url):
    path = urlparse(url).path.lower()
    return " ".join(part.replace("-", " ") for part in path.split("/") if part)


def path_words(url):
    return set(path_blob(url).split())


def clean_heading(text):
    if text.lower().startswith("back "):
        text = text[5:]
    return text[:180].strip()


def promo_heading(heading):
    key = " ".join(heading.lower().split())
    if any(phrase in key for phrase in PROMO):
        return True
    return "%" in heading and "off" in key


def skip_line(text):
    key = " ".join(text.lower().split()).strip(" :")
    if key in SKIP_LINES or key.startswith("view this post on instagram"):
        return True
    if key.startswith("a post shared by") or key.startswith("you might also like"):
        return True
    if key.startswith("valid:") or key.startswith("photo:"):
        return True
    if text.endswith("…") or text.endswith("..."):
        return True
    return len(text) < 30


def unique_id(chunk_id, used):
    if chunk_id not in used:
        used.add(chunk_id)
        return chunk_id
    number = 2
    while f"{chunk_id}-{number}" in used:
        number += 1
    chosen = f"{chunk_id}-{number}"
    used.add(chosen)
    return chosen
