import math
import re
from xml.etree import ElementTree

from bs4 import BeautifulSoup

from core.places import RADIUS_KM
from core.schema import Chunk
from sources.chunking import pack
from sources.wikivoyage import get

GEO_URL = "https://whc.unesco.org/"
XML_URL = "https://whc.unesco.org/en/list/xml/"
NON_WORD = re.compile(r"[^A-Za-z0-9]+")


def collect_heritage(centers):
    print("[unesco] downloading heritage list", flush=True)
    geo = get(
        GEO_URL,
        {
            "cid": 31,
            "l": "en",
            "mode": "geojson",
            "order": "country",
        },
    ).json()
    if "features" not in geo:
        raise RuntimeError("UNESCO GeoJSON did not include features")
    print(f"[unesco] {len(geo['features'])} geo features", flush=True)
    details = site_details(get(XML_URL).content)
    print(f"[unesco] {len(details)} sites in the list XML", flush=True)
    chunks = []
    used_ids = set()
    for feature in geo["features"]:
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates")
        if not coordinates or len(coordinates) < 2:
            continue
        lon, lat = coordinates[0], coordinates[1]
        nearest, distance = nearest_city(lat, lon, centers)
        if distance > RADIUS_KM:
            continue
        props = feature.get("properties") or {}
        site_id = str(props.get("id_no") or "")
        if not site_id:
            raise RuntimeError("UNESCO component is missing an id")
        component = props.get("component_name") or props.get("title") or site_id
        site_title = props.get("title") or component
        info = details.get(site_id, {})
        paragraphs = [lead_line(site_title, component, info.get("category", ""))]
        if info.get("description"):
            paragraphs.append(info["description"])
        prefix = f"{nearest['name']} — {component} — Overview"
        texts = pack(prefix, paragraphs)
        for index, text in enumerate(texts):
            chunk_id = unique_id(f"unesco:{site_id}:{slug(component)}#{index}", used_ids)
            chunks.append(
                Chunk(
                    id=chunk_id,
                    parent_id=f"wikivoyage:{nearest['name']}",
                    name=component,
                    destination=nearest["name"],
                    region=nearest["region"],
                    country=nearest["country"],
                    entity_type="heritage_site",
                    source="unesco",
                    section="Overview",
                    topic="other",
                    source_url=info.get("url") or f"https://whc.unesco.org/en/list/{site_id}",
                    text=text,
                )
            )
            print(
                f"[unesco] {nearest['name']}: {component} ({distance:.1f} km)",
                flush=True,
            )
    print(f"[unesco] kept {len(chunks)} chunks", flush=True)
    return chunks


def site_details(xml_bytes):
    root = ElementTree.fromstring(xml_bytes)
    details = {}
    for row in root.findall("row"):
        site_id = (row.findtext("id_number") or "").strip()
        if not site_id:
            continue
        details[site_id] = {
            "description": plain_text(row.findtext("short_description") or ""),
            "category": (row.findtext("category") or "").strip(),
            "url": (row.findtext("http_url") or "").strip(),
        }
    if not details:
        raise RuntimeError("UNESCO list XML had no sites")
    return details


def nearest_city(lat, lon, centers):
    nearest = None
    distance = None
    for city in centers:
        km = haversine_km(lat, lon, city["lat"], city["lon"])
        if distance is None or km < distance:
            nearest = city
            distance = km
    return nearest, distance


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def lead_line(site_title, component, category):
    parts = [site_title]
    if component != site_title:
        parts.append(component)
    if category:
        parts.append(category)
    return ". ".join(parts)


def plain_text(value):
    return " ".join(BeautifulSoup(value, "html.parser").get_text(" ", strip=True).split())


def slug(value):
    cleaned = NON_WORD.sub("_", value).strip("_")
    return cleaned or "component"


def unique_id(chunk_id, used_ids):
    if chunk_id not in used_ids:
        used_ids.add(chunk_id)
        return chunk_id
    number = 2
    while f"{chunk_id}-{number}" in used_ids:
        number += 1
    chosen = f"{chunk_id}-{number}"
    used_ids.add(chosen)
    return chosen
