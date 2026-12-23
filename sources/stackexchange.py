"""Real traveler questions and answers about each destination, from Travel Stack Exchange.

Uses the free official API (https://api.stackexchange.com). No key is needed: the limit
without one is 300 requests a day, and each destination uses 2.
Questions are found by the destination's tag on travel.stackexchange.com
("Split" -> tag "split", "New York City" -> tag "new-york-city").
Content is CC BY-SA and the API terms require showing Stack Exchange as the source,
so every passage names it and links to its question.
"""

import time
from html import unescape

from bs4 import BeautifulSoup

from core.schema import Chunk
from sources.chunking import ascii_id, pack
from sources.wikivoyage import get

API = "https://api.stackexchange.com/2.3"
QUESTIONS_PER_DESTINATION = 10
ANSWERS_PER_QUESTION = 3
TAG_TOPICS = {
    "public-transport": "transit",
    "buses": "transit",
    "trains": "transit",
    "ferries": "transit",
    "taxis": "transit",
    "airport-transfer": "transit",
    "food-and-drink": "food",
    "restaurants": "food",
    "accommodation": "sleep",
    "hotels": "sleep",
    "hostels": "sleep",
    "safety": "safety",
    "weather": "climate",
    "seasonal": "climate",
}


def collect_stackexchange(cities):
    print("[stackexchange] starting", flush=True)
    chunks = []
    for city in cities:
        tag = ascii_id(city["name"]).lower().replace(" ", "-")
        questions = fetch("/questions", tagged=tag)
        if not questions:
            print(f"[stackexchange] WARNING no questions tagged '{tag}' for {city['name']}", flush=True)
            continue
        ids = ";".join(str(question["question_id"]) for question in questions)
        answers = {}
        for answer in fetch(f"/questions/{ids}/answers", pagesize=100):
            answers.setdefault(answer["question_id"], []).append(answer)
        city_chunks = []
        for question in questions:
            city_chunks.extend(question_chunks(question, answers.get(question["question_id"], []), city))
        print(f"[stackexchange] {city['name']}: {len(questions)} questions, {len(city_chunks)} chunks", flush=True)
        chunks.extend(city_chunks)
    print(f"[stackexchange] kept {len(chunks)} chunks", flush=True)
    return chunks


def fetch(path, **params):
    """One API call, highest-voted first, with question and answer bodies included."""
    query = {
        "site": "travel",
        "sort": "votes",
        "order": "desc",
        "filter": "withbody",
        "pagesize": QUESTIONS_PER_DESTINATION,
        **params,
    }
    data = get(API + path, params=query).json()
    if data.get("backoff"):
        # The API can ask clients to wait this many seconds before the next call.
        time.sleep(data["backoff"])
    return data.get("items", [])


def question_chunks(question, answers, city):
    best = sorted(answers, key=lambda answer: answer["score"], reverse=True)[:ANSWERS_PER_QUESTION]
    replies = [f"Answer ({answer['score']} votes): {plain(answer['body'])}" for answer in best if answer["score"] > 0]
    if not replies:
        return []  # a question with no useful answer doesn't help the chatbot
    title = unescape(question["title"])
    paragraphs = [f"Question: {plain(question['body'])}", *replies]
    prefix = f"{city['name']} — Travel Stack Exchange — {title}"
    topic = next((TAG_TOPICS[tag] for tag in question["tags"] if tag in TAG_TOPICS), "other")
    id_city = ascii_id(city["name"]) or "city"
    return [
        Chunk(
            id=f"stackexchange:{id_city}#{question['question_id']}#{index}",
            parent_id=f"wikivoyage:{city['name']}",
            name=title,
            destination=city["name"],
            region=city["region"],
            country=city["country"],
            entity_type="city",
            source="stackexchange",
            section="Traveler questions",
            topic=topic,
            source_url=question["link"],
            text=text,
        )
        for index, text in enumerate(pack(prefix, paragraphs))
    ]


def plain(body):
    return " ".join(BeautifulSoup(body, "html.parser").get_text(" ", strip=True).split())
