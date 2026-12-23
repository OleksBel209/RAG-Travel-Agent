"""Pages about each destination from trusted travel sites, found with the Tavily search API.

Only sites in TRUSTED_SITES are searched (Tavily's include_domains is a hard filter),
so random websites never get in. Edit the list to add or remove sites.
Free plan: 1,000 credits a month, no card. A basic search costs 1 credit, so one ingest
run costs len(SEARCHES) x number of destinations (2 x 10 = 20 credits now).
Needs TAVILY_API_KEY in .env (free key at https://app.tavily.com).
"""

import os
from urllib.parse import urlparse

import requests

from core.schema import Chunk
from sources.chunking import ascii_id, pack
from sources.tourism import skip_line

SEARCH_URL = "https://api.tavily.com/search"
TRUSTED_SITES = [
    "lonelyplanet.com",
    "ricksteves.com",
    "nomadicmatt.com",
    "cntraveler.com",
    "afar.com",
    "timeout.com",
    "theguardian.com/travel",
    "bbc.com/travel",
]
SEARCHES = (
    ("{name}, {country}: what it is like to visit, daily life and local culture", "overview"),
    ("{name}, {country}: local tips, typical costs and mistakes to avoid", "other"),
)
RESULTS_PER_SEARCH = 5
MAX_PAGE_CHARS = 8000  # ponytail: keeps the start of long pages only. Raise it if answers miss details.


def collect_tavily(cities):
    print("[tavily] starting", flush=True)
    key = os.environ["TAVILY_API_KEY"]
    chunks = []
    for city in cities:
        seen = set()
        city_chunks = []
        for template, topic in SEARCHES:
            query = template.format(name=city["name"], country=city["country"])
            for result in search(key, query):
                if result["url"] in seen:
                    continue  # the same page can come back from both searches
                seen.add(result["url"])
                city_chunks.extend(result_chunks(result, topic, city))
        print(f"[tavily] {city['name']}: {len(seen)} pages, {len(city_chunks)} chunks", flush=True)
        chunks.extend(city_chunks)
    print(f"[tavily] kept {len(chunks)} chunks", flush=True)
    return chunks


def search(key, query):
    response = requests.post(
        SEARCH_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "query": query,
            "search_depth": "basic",
            "max_results": RESULTS_PER_SEARCH,
            "include_domains": TRUSTED_SITES,
            "include_raw_content": "text",
        },
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Tavily search failed ({response.status_code}): {response.text[:200]}")
    return response.json().get("results", [])


def result_chunks(result, topic, city):
    url = result["url"]
    text = (result.get("raw_content") or result.get("content") or "")[:MAX_PAGE_CHARS]
    lines = (" ".join(line.split()) for line in text.splitlines())
    paragraphs = [line for line in lines if line and not skip_line(line)]
    if not paragraphs:
        return []
    site = urlparse(url).netloc.removeprefix("www.")
    title = " ".join((result.get("title") or site).split())[:150]
    prefix = f"{city['name']} — {site} — {title}"
    id_city = ascii_id(city["name"]) or "city"
    id_page = ascii_id(site + urlparse(url).path)
    return [
        Chunk(
            id=f"tavily:{id_city}#{id_page}#{index}",
            parent_id=f"wikivoyage:{city['name']}",
            name=title,
            destination=city["name"],
            region=city["region"],
            country=city["country"],
            entity_type="city",
            source="tavily",
            section=title,
            topic=topic,
            source_url=url,
            text=chunk_text,
        )
        for index, chunk_text in enumerate(pack(prefix, paragraphs))
    ]
