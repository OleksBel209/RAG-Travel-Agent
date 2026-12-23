"""Answer questions: Groq picks which live lookups to run, as LangChain tools, and answers from what they return."""

from datetime import date

from langchain.agents import create_agent
from langchain_core.tools import tool
from pydantic import BaseModel

from core.contract import Constraints, Trip
from core.places import find_city
from planner import chats
from planner.agents import hours_lines, weather_lines
from planner.groq import model, send
from planner.travel import LOOKUP_ERRORS, around, between, find_on_map

# Steps the agent may take for one question: each round of lookups is two.
MAX_STEPS = 12

PROMPT = """You answer a traveler's question about the weather, a place's opening hours, or how long it takes to get somewhere. Look the facts up with the tools. Reply with the answer only, in one to three short sentences, or up to two per city when it is about several.

- A question that names no city is about every city of the trip. One that gives no day is about the trip's days, for each city its own.
- Use only what the tools return and the travel times listed with the trip. Never state weather, hours, or times from memory.
- For travel times, give every way there is, in the order given, which is fastest first. Do not look up a time that is already listed.
- If there is no forecast yet, say so, and give what past years were like.
- If a tool says a check failed or found nothing, say so plainly. Do not run it again.
- If the city or the days are missing and the trip does not give them, ask for them. Do not guess.
"""


class Stay(BaseModel):
    city: str
    first_day: date
    last_day: date


@tool
def weather(stays: list[Stay]) -> str:
    """The weather in one or more cities, for each from its first_day to its last_day. Ask for every city in one call.

    It is the forecast or, for days too far ahead, what past years were like.
    """
    lines = []
    for stay in stays:
        if find_city(stay.city):
            lines += [f"{stay.city}: {line}" for line in weather_lines(stay.city, *sorted((stay.first_day, stay.last_day)))]
        else:
            lines.append(f"{stay.city}: no weather, because it is not one of the cities the guides cover.")
    return "\n".join(lines)


@tool
def opening_hours(place: str, city: str) -> str:
    """The opening hours of one place in a city, for every day of the week."""
    return "\n".join(hours_lines([place], city))


@tool
def travel_time(start: str, end: str, city: str = "", day: date | None = None) -> str:
    """How long it takes to get from start to end by every way there is, fastest first.

    start and end are two cities, or two places in the same city. For places, city is the city they are in.
    """
    on = day.isoformat() if day else None
    first, second = find_city(start), find_city(end)
    if first and second:
        return "\n".join(between(first["name"], second["name"], on))
    try:
        found = find_on_map([start, end], city)
        lost = [name for name, place in found.items() if place is None]
        if lost:
            return f"Google Maps has no match for {' or '.join(lost)}."
        return "\n".join(around([(name, 1, place) for name, place in found.items()], city, Constraints(start_date=on)))
    except LOOKUP_ERRORS as error:
        return f"The travel time check failed: {error}"


TOOLS = [weather, opening_hours, travel_time]


def answer_question(text: str, trips: list[Trip], history: str = "") -> str:
    """Answer one question. history is the conversation so far, so "and on Sunday?" makes sense."""
    stops = [f"Stops in {trip.destination}: {', '.join(stop.name for stop in trip.stops)}" for trip in trips if trip.stops]
    times = [line for trip in trips for line in (*trip.arrive, *trip.around)]
    about = "\n".join(
        [f"Today: {date.today().isoformat()}", f"Trip: {chats.dates(trips) or 'none yet'}", *stops, *times, "", history, "", f"Question: {text}"]
    )
    agent = create_agent(model(), TOOLS, system_prompt=PROMPT).with_config(recursion_limit=MAX_STEPS)
    reply = send(agent, {"messages": [("user", about)]})["messages"][-1].text.strip()
    if not reply:
        raise RuntimeError("model returned no text")
    return reply
