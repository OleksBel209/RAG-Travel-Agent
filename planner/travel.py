"""How long it takes to get around: between a day's stops, and from one city to the next. Always fastest first."""

from datetime import date, timedelta
from typing import Literal
from urllib.parse import urlparse

import requests
from pydantic import BaseModel, ConfigDict, Field

from core.contract import Constraints
from core.places import find_city
from planner.answer import plan_days
from planner.groq import structured
from planner.live import RouteTime, Suggestion, routes, suggestions, ways_between

# Errors from a live lookup. The step still goes ahead, with a note in place of the fact.
LOOKUP_ERRORS = (RuntimeError, ValueError, requests.RequestException)
WORDS = {"DRIVE": "car", "TRANSIT": "public transport", "BICYCLE": "bike", "WALK": "walk"}

PICK_PROMPT = """You pick places from the suggestions a map's search bar gives, the way a person does after typing a name. Reply with the structured object only.

picks: one entry per numbered place. option is the number of the suggestion that is that place, or null.
- The map may spell the name differently, shorten it, or lengthen it. "Schilo's Deli" is "Schilo's Delicatessen".
- A place just outside the city still counts. Crandon Park Beach is on Key Biscayne, next to Miami.
- Prefer the place itself to a parking lot, bus stop, or shop named after it.
- Use null when no suggestion is the place. Do not settle for a different place that only shares a word.
"""

WAYS_PROMPT = """You read web pages about getting from one city to another. Reply with the structured object only.

ways: one entry per way the pages give a travel time for: flight, train, bus, car, or ferry.
- minutes: the typical total time. For a flight, the time in the air of a direct flight, or of the fastest flight when none is direct.
- fare: the typical one-way price as the pages give it, with its currency, such as "$85-260". Empty when they give none.
- source: the address of the page the time comes from.
- Use only what the pages say. Leave out a way they give no time for. Ignore times for the opposite direction or other cities.
"""


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    place: int
    option: int | None = None


class Picks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    picks: list[Pick] = Field(default_factory=list)


class Way(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["flight", "train", "bus", "car", "ferry"]
    minutes: int = Field(ge=1)
    fare: str = ""
    source: str = ""


class Ways(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ways: list[Way] = Field(default_factory=list)


def find_on_map(names: list[str], city: str) -> dict[str, Suggestion | None]:
    """Each name's place on Google Maps, or None. Groq picks from what the search bar offers."""
    offered = {name: suggestions(name, city) for name in names}
    if not any(offered.values()):
        return dict.fromkeys(names)
    asked = "\n\n".join(
        f"Place {number}: {name}\n" + ("\n".join(f"  {index}. {option.text}" for index, option in enumerate(offered[name], start=1)) or "  (no suggestions)")
        for number, name in enumerate(names, start=1)
    )
    picked = {pick.place: pick.option for pick in structured(PICK_PROMPT, f"City: {city}\n\n{asked}", Picks).picks}
    found = {}
    for number, name in enumerate(names, start=1):
        option = picked.get(number)
        found[name] = offered[name][option - 1] if option and option <= len(offered[name]) else None
        print(f"[map] {name}: {found[name].text if found[name] else 'not found'}", flush=True)
    return found


def around(found: list[tuple[str, int, Suggestion]], city: str, hard: Constraints) -> list[str]:
    """Travel times from each stop to the next one on the same day, by every way there is."""
    labels = plan_days(hard)
    lines = []
    for day in sorted({day for _name, day, _place in found}):
        stops = [(name, place) for name, on, place in found if on == day]
        when = (date.fromisoformat(hard.start_date) + timedelta(days=day - 1)).isoformat() if hard.start_date else None
        legs = [
            f"- {name} to {following}: {_ways(routes({'placeId': place.id}, {'placeId': after.id}, when, lon=find_city(city)['lon']))}"
            for (name, place), (following, after) in zip(stops, stops[1:])
        ]
        if legs and day <= len(labels):
            lines.append(labels[day - 1])
        lines.extend(legs)
    return lines


def between(origin: str, destination: str, day: str | None) -> list[str]:
    """Ways to get from one city to the next, fastest first, with typical fares.

    Flights, trains, and buses come from the web, because no free service has
    live fares. Google adds the driving time and the train or bus on the day itself.
    """
    options, problems = [], []
    try:
        pages = f"From {origin} to {destination}\n\n{ways_between(origin, destination)}"
        for way in structured(WAYS_PROMPT, pages, Ways).ways:
            time = _time(way.minutes) + (" in the air" if way.mode == "flight" else "")
            fare = f", typically {way.fare}" if way.fare else ""
            site = urlparse(way.source).netloc.removeprefix("www.")
            options.append((way.minutes, way.mode, f"{way.mode}: {time}{fare}{f' ({site})' if site else ''}"))
    except LOOKUP_ERRORS as error:
        problems.append(f"- Flights, trains, and buses could not be looked up: {error}")
    try:
        start, end = find_city(origin), find_city(destination)
        for way in routes(_point(start), _point(end), day, ("DRIVE", "TRANSIT"), start["lon"]):
            if way.mode == "DRIVE":
                options = [option for option in options if option[1] != "car"]
                options.append((way.minutes, "car", f"car: {_time(way.minutes)} (Google Maps)"))
            else:
                fare = f", {way.fare}" if way.fare else ""
                options.append((way.minutes, "timetable", f"train or bus by that day's timetable: {_time(way.minutes)}{fare} (Google Maps)"))
    except LOOKUP_ERRORS as error:
        print(f"[travel] {error}", flush=True)
    on = f" on {date.fromisoformat(day):%a %b} {date.fromisoformat(day).day}" if day else ""
    lines = [f"- {line}" for _minutes, _mode, line in sorted(options)]
    return [f"Getting from {origin} to {destination}{on}:", *(lines or ["- No travel times were found."]), *problems]


def _ways(ways: list[RouteTime]) -> str:
    """Every way there is, in the order given, such as "car 9 min, public transport 14 min (2.50 USD), walk 31 min"."""
    parts = [f"{WORDS[way.mode]} {_time(way.minutes)}" + (f" ({way.fare})" if way.fare else "") for way in ways]
    return ", ".join(parts) or "Google Maps has no route"


def _time(minutes: int) -> str:
    hours, rest = divmod(minutes, 60)
    return " ".join(part for part in (f"{hours} h" if hours else "", f"{rest} min" if rest or not hours else "") if part)


def _point(city: dict) -> dict:
    return {"location": {"latLng": {"latitude": city["lat"], "longitude": city["lon"]}}}
