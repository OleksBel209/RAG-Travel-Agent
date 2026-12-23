import re
import unicodedata
from collections import Counter
from urllib.parse import quote

import mwparserfromhell as mwp
from bs4 import BeautifulSoup
from mwparserfromhell.nodes import (
    Comment,
    ExternalLink,
    Heading,
    HTMLEntity,
    Tag,
    Template,
    Text,
    Wikilink,
)

from core.schema import Chunk

LISTINGS = {"see", "do", "eat", "drink", "sleep", "buy", "listing", "go"}
DROP = {
    "pagebanner",
    "geo",
    "mapframe",
    "mapshape",
    "mapshapes",
    "mapmask",
    "ispartof",
    "otheruses",
    "other uses",
    "routebox",
    "usabledistrict",
    "guidecity",
    "guideborough",
    "guidedistrict",
    "printdistricts",
    "regionlist",
    "disclaimerbox",
    "disclaimer",
    "citation",
    "reflist",
    "marker",
    "graph",
    "climate chart",
    "climate",
    "flag",
    "flagicon",
    "legend",
    "commons",
    "wikidata",
    "wikipedia",
    "outline",
    "outlinecity",
    "related",
    "seealso",
    "see also",
    "quickbar",
    "infobox",
    "wide image",
    "wideimage",
    "gallery",
    "multiple image",
}
QUOTES = re.compile(r"'{2,}")

TARGET = 1600
CAP = 2000
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
TOPIC_LABELS = (
    ("food", "Food"),
    ("sleep", "Sleep"),
    ("activities", "Things to do"),
    ("transit", "Getting around"),
    ("overview", "Overview"),
    ("climate", "Climate"),
    ("safety", "Safety"),
    ("other", "Other"),
)
PRICE_BANDS = (
    ("budget", "Budget"),
    ("mid-range", "Mid-range"),
    ("splurge", "Splurge"),
)
TOPICS = tuple(value for value, _label in TOPIC_LABELS)
HEADING_TOPIC = {
    "eat": "food",
    "drink": "food",
    "sleep": "sleep",
    "see": "activities",
    "do": "activities",
    "museums": "activities",
    "parks": "activities",
    "by bus": "transit",
    "by subway": "transit",
    "by train": "transit",
    "by public transit": "transit",
    "get around": "transit",
    "get in": "transit",
    "understand": "overview",
    "history": "overview",
    "overview": "overview",
    "climate": "climate",
    "stay safe": "safety",
}
HEADING_BAND = {
    "budget": "budget",
    "mid-range": "mid-range",
    "mid range": "mid-range",
    "splurge": "splurge",
}
WINTER_WORD = re.compile(r"\bwinters?\b", re.I)
SUMMER_WORD = re.compile(r"\bsummers?\b", re.I)
WINTER = re.compile(r"\b(winters?|january|february|december|cold|snow|freezing|freezes)\b", re.I)
SUMMER = re.compile(r"\b(summers?|june|july|august|hot|heat|humid|arid)\b", re.I)
SEASON = re.compile(
    r"\b(winters?|summers?|spring|autumn|fall|january|february|march|april|may|june|july|august|september|october|november|december|warm|hot|cold|mild|arid|humid|snow|rain)\b",
    re.I,
)
DAYLIGHT = re.compile(r"\b(sun is up|sunrise|sunset|sun sets|sun rises|daylight)\b", re.I)
COORD = re.compile(r"\b-?\d{1,3}\.\d+\s+-?\d{1,3}\.\d+\b")
LEADING_COORD = re.compile(
    r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?\s+-?\d{1,3}\.\d+\s+-?\d{1,3}\.\d+\b"
)
ABBREVIATION = re.compile(r"\b(?:[A-Z]\.){1,3}(?=\s+[a-z])|\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr)\.(?=\s)")


def pack(prefix, paragraphs):
    overhead = len(prefix) + 2
    if overhead >= CAP:
        raise RuntimeError("context line exceeds the chunk cap")
    limit = CAP - overhead
    target = max(1, TARGET - overhead)
    pieces = []
    buffer = []
    size = 0
    for paragraph in paragraphs:
        for part in split_long(paragraph, limit):
            added = len(part) if not buffer else 2 + len(part)
            if buffer and size + added > target:
                pieces.append("\n\n".join(buffer))
                buffer = [part]
                size = len(part)
            else:
                buffer.append(part)
                size += added
    if buffer:
        pieces.append("\n\n".join(buffer))
    texts = [f"{prefix}\n\n{piece}" for piece in pieces]
    for text in texts:
        if len(text) > CAP:
            raise RuntimeError("chunk exceeded the cap")
    print(f"[chunking] packed {len(texts)}: {prefix}", flush=True)
    return texts


def split_long(text, limit):
    if len(text) <= limit:
        return [text]
    parts = []
    buffer = ""
    for sentence in SENTENCE_BREAK.split(text):
        if len(sentence) > limit:
            if buffer:
                parts.append(buffer)
                buffer = ""
            start = 0
            while start < len(sentence):
                end = min(start + limit, len(sentence))
                if end < len(sentence):
                    space = sentence.rfind(" ", start + limit // 2, end)
                    if space != -1:
                        end = space
                piece = sentence[start:end].strip()
                if piece:
                    parts.append(piece)
                if end == start:
                    end = start + 1
                start = end
            continue
        candidate = sentence if not buffer else f"{buffer} {sentence}"
        if buffer and len(candidate) > limit:
            parts.append(buffer)
            buffer = sentence
        else:
            buffer = candidate
    if buffer:
        parts.append(buffer)
    return parts


def sections_from_html(html):
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".mw-parser-output") or soup
    for tag in root.select(".mw-editsection, .hatnote, .toc, .noprint, script, style"):
        tag.decompose()
    sections = root.find_all("section")
    if sections:
        units = units_from_sections(sections)
    else:
        units = units_from_headings(root)
    if not units:
        raise RuntimeError("page HTML produced no text")
    return units


def units_from_sections(sections):
    units = []
    stack = []
    for section in sections:
        for nested in section.find_all("section"):
            nested.extract()
        heading_el = section.find(["h2", "h3", "h4", "h5", "h6"])
        if heading_el:
            level = int(heading_el.name[1])
            heading = " ".join(heading_el.get_text(" ", strip=True).split()) or "Overview"
            heading_el.decompose()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            path = [title for _level, title in stack]
        else:
            heading = "Overview"
            stack = []
            path = [heading]
        paragraphs = texts_from(section)
        if paragraphs:
            units.append((heading, paragraphs, path))
    return units


def units_from_headings(root):
    stack = []
    paragraphs = []
    units = []

    def flush():
        if not paragraphs:
            return
        path = [title for _level, title in stack] or ["Overview"]
        units.append((path[-1], list(paragraphs), path))
        paragraphs.clear()

    for el in root.find_all(["h2", "h3", "h4", "h5", "h6", "p", "li"]):
        if el.name in {"h2", "h3", "h4", "h5", "h6"}:
            flush()
            level = int(el.name[1])
            heading = " ".join(el.get_text(" ", strip=True).split()) or "Overview"
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            continue
        if el.find(["p", "li"]) or el.find_parent(["h2", "h3", "h4", "h5", "h6"]):
            continue
        text = " ".join(el.get_text(" ", strip=True).split())
        if text:
            paragraphs.append(text)
    flush()
    return units


def texts_from(scope):
    paragraphs = []
    for el in scope.find_all(["p", "li"]):
        if el.find(["p", "li"]):
            continue
        text = " ".join(el.get_text(" ", strip=True).split())
        if text:
            paragraphs.append(text)
    return paragraphs


def chunk_page(title, html, city):
    return build_chunks(title, sections_from_html(html), city)


def chunk_wikitext(title, wikitext, city):
    return build_chunks(title, units_from_wikitext(wikitext), city)


def units_from_wikitext(wikitext):
    code = mwp.parse(wikitext)
    units = []
    stack = []
    for section in code.get_sections(include_lead=True, include_headings=True, flat=True):
        headings = section.filter_headings()
        if headings:
            level = headings[0].level
            heading = " ".join(headings[0].title.strip_code().split()) or "Overview"
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            heading = "Overview"
            stack = []
        path = [title for _level, title in stack] or [heading]
        paragraphs = paragraphs_from(section)
        if paragraphs:
            units.append((heading, paragraphs, path))
    if not units:
        raise RuntimeError("page wikitext produced no text")
    return units


def paragraphs_from(section):
    raw = QUOTES.sub("", render_wikicode(section)).replace("\xa0", " ")
    paragraphs = []
    for block in re.split(r"\n\s*\n", raw):
        lines = []
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith(("{|", "|}", "|-", "|", "!")):
                continue
            line = line.lstrip("*#;:").strip()
            line = " ".join(line.split())
            if line:
                lines.append(line)
        if lines:
            paragraphs.append(" ".join(lines))
    return paragraphs


def render_wikicode(code):
    if code is None:
        return ""
    if not hasattr(code, "nodes"):
        return str(code)
    return "".join(render_node(node) for node in code.nodes)


def render_node(node):
    if isinstance(node, Text):
        return str(node)
    if isinstance(node, (Comment, Heading)):
        return ""
    if isinstance(node, Wikilink):
        title = str(node.title)
        if title.startswith(("File:", "Image:", "Category:", "Media:")):
            return ""
        if node.text:
            return render_wikicode(node.text)
        return title.split("#", 1)[0].replace("_", " ")
    if isinstance(node, ExternalLink):
        if node.title:
            return render_wikicode(node.title)
        return ""
    if isinstance(node, Template):
        return render_template(node)
    if isinstance(node, Tag):
        name = str(node.tag).strip().lower()
        if name in {"ref", "gallery", "imagemap", "syntaxhighlight", "math"}:
            return ""
        if name == "br":
            return "\n"
        if node.contents is not None:
            return render_wikicode(node.contents)
        return ""
    if isinstance(node, HTMLEntity):
        try:
            return node.normalize()
        except Exception:
            return " "
    return ""


def render_template(template):
    name = " ".join(str(template.name).split()).lower()
    if name in LISTINGS:
        text = format_listing(template)
        return f"\n\n{text}\n\n" if text else ""
    if name in DROP:
        return ""
    values = []
    for param in template.params:
        value = " ".join(render_wikicode(param.value).split())
        if value:
            values.append(value)
    long = [value for value in values if len(value) > 80]
    if long:
        return "\n\n" + "\n\n".join(long) + "\n\n"
    short = [value for value in values if len(value) <= 40]
    if short and len(short) <= 4:
        return " ".join(short)
    return ""


def format_listing(template):
    name = param_text(template, "name", "1")
    address = param_text(template, "address", "addr")
    content = param_text(template, "content", "description")
    hours = param_text(template, "hours")
    price = param_text(template, "price")
    bits = [bit for bit in (name, address, content, hours, price) if bit]
    return ". ".join(bits)


def param_text(template, *names):
    for name in names:
        if not template.has(name, ignore_empty=True):
            continue
        value = " ".join(render_wikicode(template.get(name).value).split())
        if value:
            return value
    return ""


def ascii_id(value):
    value = value.replace("–", "-").replace("—", "-").replace("−", "-")
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = " ".join(value.split())
    return value


def build_chunks(title, units, city):
    entity_type, parent_id, place = classify(title, city)
    id_title = ascii_id(title) or "page"
    counts = {}
    chunks = []
    for heading, paragraphs, path in units:
        topic, price_band = labels_for(path)
        prefix = f"{city['name']} — {place} — {heading}"
        id_heading = ascii_id(heading) or "section"
        for text in pack(prefix, paragraphs):
            index = counts.get(id_heading, 0)
            counts[id_heading] = index + 1
            chunks.append(
                Chunk(
                    id=f"wikivoyage:{id_title}#{id_heading}#{index}",
                    parent_id=parent_id,
                    name=place,
                    destination=city["name"],
                    region=city["region"],
                    country=city["country"],
                    entity_type=entity_type,
                    source="wikivoyage",
                    section=heading,
                    topic=topic,
                    price_band=price_band,
                    source_url=page_url(title),
                    text=text,
                )
            )
    topics = Counter(chunk.topic for chunk in chunks)
    bands = Counter(chunk.price_band for chunk in chunks if chunk.price_band)
    topic_text = ", ".join(f"{name} {topics[name]}" for name in TOPICS if topics[name])
    band_text = ", ".join(f"{name} {bands[name]}" for name in bands)
    extra = f"; {band_text}" if band_text else ""
    print(
        f"[chunking] {title}: {len(chunks)} chunks from {len(units)} sections ({topic_text}{extra})",
        flush=True,
    )
    return chunks


def labels_for(path):
    topic = None
    price_band = None
    for heading in path:
        key = norm_heading(heading)
        mapped = HEADING_TOPIC.get(key)
        if mapped:
            topic = mapped
        mapped_band = HEADING_BAND.get(key)
        if mapped_band:
            price_band = mapped_band
    return topic or "other", price_band


def norm_heading(heading):
    heading = heading.replace("–", "-").replace("—", "-").replace("−", "-")
    return " ".join(heading.lower().split())


def is_city_article(title, city):
    if title == city["name"]:
        return True
    if city["name"] in city["seeds"]:
        return False
    guides = [
        seed
        for seed in city["seeds"]
        if "/" not in seed and seed not in city["boroughs"]
    ]
    return len(guides) == 1 and title == guides[0]


def classify(title, city):
    if is_city_article(title, city):
        place = city["name"]
        return "city", f"wikivoyage:{place}", place
    if title in city["boroughs"]:
        return "borough", f"wikivoyage:{city['name']}", title
    place = title.split("/", 1)[1] if "/" in title else title
    if city["boroughs"]:
        borough = title.split("/", 1)[0]
        return "district", f"wikivoyage:{borough}", place
    return "district", f"wikivoyage:{city['name']}", place


def page_url(title):
    slug = quote(title.replace(" ", "_"), safe="/()'!$")
    return f"https://en.wikivoyage.org/wiki/{slug}"


def city_cards(chunks, cities):
    groups = {}
    for chunk in chunks:
        if chunk.entity_type == "city" and chunk.name == chunk.destination:
            groups.setdefault(chunk.destination, []).append(chunk)
    missing = [city["name"] for city in cities if city["name"] not in groups]
    if missing:
        raise RuntimeError("no city page chunks for " + ", ".join(missing))
    cards = [build_city_card(groups[city["name"]]) for city in cities]
    print(f"[chunking] {len(cards)} city cards", flush=True)
    return cards


def build_city_card(group):
    sample = group[0]
    character = character_line(group)
    seasons = season_sentences(group)
    if not character:
        raise RuntimeError(f"no character line for {sample.destination}")
    prefix = f"{sample.destination} — {sample.destination} — Overview"
    text = fit_card(prefix, character, seasons)
    print(f"[chunking] destination card {sample.destination}: {len(text)} chars", flush=True)
    return Chunk(
        id=f"destination-card:{ascii_id(sample.destination) or 'destination'}",
        parent_id=f"wikivoyage:{sample.destination}",
        name=sample.destination,
        destination=sample.destination,
        region=sample.region,
        country=sample.country,
        entity_type="destination_card",
        source="wikivoyage",
        section="Overview",
        topic="overview",
        source_url=sample.source_url,
        text=text,
    )


def character_line(group):
    for section in ("Overview", "Understand"):
        for sentence in sentences_of(group, section):
            if len(sentence) >= 40 and not sentence.endswith("?") and not COORD.search(sentence):
                return sentence
    return ""


def season_sentences(group):
    rows = [
        sentence
        for sentence in sentences_of(group, "Climate")
        if len(sentence) >= 40 and not DAYLIGHT.search(sentence) and not short_coord(sentence)
    ]
    both = [
        sentence
        for sentence in rows
        if WINTER_WORD.search(sentence) and SUMMER_WORD.search(sentence)
    ]
    if both:
        return [both[0]]
    picked = []
    for word in (WINTER_WORD, SUMMER_WORD):
        sentence = first_season(rows, word) or first_season(rows, WINTER if word is WINTER_WORD else SUMMER)
        if sentence and sentence not in [item for _index, item in picked]:
            picked.append((rows.index(sentence), sentence))
    if not picked:
        for index, sentence in enumerate(rows):
            if SEASON.search(sentence):
                picked.append((index, sentence))
            if len(picked) == 2:
                break
    picked.sort()
    return [sentence for _index, sentence in picked]


def first_season(rows, word):
    leading = [sentence for sentence in rows if word.search(sentence[:24])]
    if leading:
        return leading[0]
    for sentence in rows:
        if word.search(sentence):
            return sentence
    return None


def short_coord(sentence):
    return bool(COORD.search(sentence)) and len(sentence) < 120


def sentences_of(group, section):
    text = "\n".join(section_body(chunk) for chunk in group if chunk.section == section)
    shielded = ABBREVIATION.sub(lambda match: match.group(0).replace(".", "\u0001"), text)
    found = []
    for sentence in SENTENCE_BREAK.split(shielded):
        sentence = " ".join(sentence.replace("\u0001", ".").split())
        sentence = LEADING_COORD.sub("", sentence)
        sentence = " ".join(sentence.split())
        if sentence and sentence[0].isupper():
            found.append(sentence)
    return found


def section_body(chunk):
    prefix = f"{chunk.destination} — {chunk.name} — {chunk.section}\n\n"
    text = chunk.text
    if text.startswith(prefix):
        text = text[len(prefix) :]
    return text.strip()


def fit_card(prefix, character, seasons):
    chosen = list(seasons)
    while True:
        parts = [character]
        if chosen:
            parts.append(" ".join(chosen))
        text = prefix + "\n\n" + "\n\n".join(parts)
        if len(text) <= CAP:
            return text
        if not chosen:
            break
        chosen.pop()
    room = CAP - len(prefix) - 2
    trimmed = character[:room].rsplit(" ", 1)[0].strip(" ,;:")
    if len(trimmed) < 40:
        raise RuntimeError("city card exceeded the cap")
    text = f"{prefix}\n\n{trimmed}"
    if len(text) > CAP:
        raise RuntimeError("city card exceeded the cap")
    return text
