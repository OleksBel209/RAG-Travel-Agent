"""Offline checks for the planner. No API calls.

    python tests.py
"""

import json
import tempfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import requests
from groq import BadRequestError
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.errors import GraphRecursionError

from core.contract import Change, Constraints, Message, ParsedRequest, Part, Plan, Request, Stop, Trip
from core.places import find_city
from core.schema import Chunk
from planner import agents, answer, chats, consensus, groq, live, orchestrate, retrieve, tools, travel
from planner.answer import day_labels, passage_count, plan_days
from planner.live import DailyForecast, HotelStay, PastDay, RouteTime, Suggestion


def swap(module, **names):
    """Replace names in a module for one with block."""
    return patch.multiple(module, **names)


def trip(city="Madrid", itinerary="Madrid\n\nDay 1 (Tue Dec 15). Prado.", soft=("art",), **hard):
    hard = {"destination": city, "start_date": "2026-12-15", "end_date": "2026-12-17", **hard}
    return Trip(
        sentence=f"{city}, art",
        parsed=ParsedRequest(hard=Constraints(**hard), soft=list(soft)),
        destination=city,
        itinerary=itinerary,
        stops=[Stop(name="Prado")],
    )


def passage(name, city="Madrid"):
    return Chunk(id=name, parent_id="p", name=name, destination=city, region="r", country="Spain",
                 entity_type="district", source="tourism", section="Overview", topic="activities", text=f"{name} text")


def on(year, month, day):
    """A stand-in for the date class whose today is fixed."""

    class Pinned(date):
        @classmethod
        def today(cls):
            return date(year, month, day)

    return Pinned


def check_dates():
    assert day_labels("2026-12-15", "2026-12-17") == ["Day 1 (Tue Dec 15)", "Day 2 (Wed Dec 16)", "Day 3 (Thu Dec 17)"]
    assert Constraints(start_date="2026-12-15").month == 12
    for bad in ({"start_date": "2026-12-20", "end_date": "2026-12-15"}, {"start_date": "Dec 15"}):
        try:
            Constraints(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    assert Message(kind="change", dates=["2026-12-17", "2026-12-16", ""]).dates == ["2026-12-16", "2026-12-17"]
    # Dates win over a stated length. A start and a length give the end. A length alone gives numbered days.
    assert Constraints(start_date="2026-12-15", end_date="2026-12-25", trip_days=5).trip_days == 11
    assert Constraints(start_date="2026-12-30", trip_days=4).end_date == "2027-01-02"
    assert plan_days(Constraints(trip_days=3)) == ["Day 1", "Day 2", "Day 3"]
    assert plan_days(Constraints(month=12)) == []
    assert [passage_count(["Day"] * n) for n in (0, 3, 10, 30)] == [8, 8, 10, 12]
    assert find_city("NYC")["name"] == "New York City" and find_city("Paris") is None and find_city(None) is None


def check_retrieve():
    """Every wish gets an equal share, and the city is picked on all of them."""
    calls = []

    def search(query, cities, k):
        calls.append(query)
        return [passage(f"{query} {n}", cities[0]) for n in range(k)]

    with swap(retrieve, search=search):
        names = [chunk.name for chunk in retrieve.balanced(["art", "food"], "Madrid", 4)]
        assert names == ["art 0", "food 0", "art 1", "food 1"]
        assert [c.name for c in retrieve.balanced(["art"], "Madrid", 2, {"art 0"})] == ["art 1", "art 2"]
        # A named city is used as asked. A cheap trip there searches for cheap things.
        calls.clear()
        cheap = ParsedRequest(hard=Constraints(destination="NYC", cost_level_max=1), soft=["art"])
        assert retrieve.retrieve(cheap, 4)[0] == "New York City" and calls == ["budget art"]
        assert retrieve.retrieve(ParsedRequest(hard=Constraints(destination="Paris"))) == ("", [])
        assert retrieve.retrieve(ParsedRequest()) == ("", [])  # nothing asked for

    # Food alone would pick A. B is good at both.
    ranked = {"art": ["B", "B", "C"], "food": ["A", "B", "C"]}
    with swap(retrieve, search=lambda query, cities, k: [passage(f"{query}{i}", c) for i, c in enumerate(ranked[query])]):
        assert retrieve._best_city(["art", "food"], ["A", "B", "C"]) == "B"


def check_coverage():
    """A plan that gives a wish too little is written again with more passages for it, at most REWRITES times."""
    tries, results = [], iter([(["art"], ["art"]), ([], [])])

    def write(chunks, short):
        tries.append(([chunk.name for chunk in chunks], short))
        return Plan(itinerary=f"try {len(tries)}")

    extra = lambda wishes, city, k, skip: [passage("museum")]
    with swap(answer, coverage=lambda wishes, plan: next(results), balanced=extra):
        plan, missing = answer.write_covered(write, ["art", "food"], "Madrid", [passage("cafe")])
    assert plan.itinerary == "try 2" and missing == []
    assert tries == [(["cafe"], []), (["museum", "cafe"], ["art"])]

    # It gives up after REWRITES, and says only what has no stop at all. Never more passages than one call can take.
    tries.clear()
    with swap(answer, coverage=lambda wishes, plan: (["art", "food"], ["art"]), balanced=extra):
        plan, missing = answer.write_covered(write, ["art", "food"], "Madrid", [passage(str(n)) for n in range(answer.MAX_PASSAGES)])
    assert missing == ["art"] and len(tries) == 1 + answer.REWRITES and len(tries[-1][0]) == answer.MAX_PASSAGES

    def check(*stops, met=()):
        entries = [dict(stop=n, wishes=list(wishes)) for n, wishes in enumerate(stops, start=1)]
        with swap(answer, structured=lambda system, content, schema: schema(stops=entries, met=list(met))):
            return answer.coverage(["art", "food"], Plan(itinerary="plan"))

    assert check([1], [1], [2], [2], [2]) == ([], [])  # a fair share
    assert check([1], [2], [2], [2]) == (["art"], [])  # too few, but not missing
    assert check([2], []) == (["art"], ["art"])
    assert check([2], [2], [2], met=[1]) == ([], [])  # a mood, met without a stop of its own
    assert check() == (["art", "food"], ["art", "food"])
    assert answer.coverage([], Plan(itinerary="plan")) == ([], [])


def check_writer():
    seen = {}

    def structured(system, content, schema):
        seen.update(system=system, content=content)
        return Plan(itinerary="Day 1. Prado.")

    with swap(answer, structured=structured):
        plan = answer.write_plan("Alex: art. Jordan: food.", ParsedRequest(soft=["art", "food"]), "Madrid", [passage("Prado")],
                                 travelers=[("Alex", ["art"]), ("Jordan", ["food"])], missing=["food"])
    assert plan.itinerary == "Madrid\n\nDay 1. Prado."  # the city is always the heading
    assert "Compromise:" in seen["system"] and "- Alex: art" in seen["content"]
    assert "Give them as many as the others: food" in seen["content"]


def person(name, soft=(), **hard):
    return Part(traveler=name, hard=Constraints(**hard), soft=list(soft))


def check_consensus():
    """One leg per city in order. People who share a city are merged, and clashes are explained."""
    planned, clash = consensus.legs([person("", ["art"], destination="Chicago"), person("", ["food"], destination="Miami")])
    assert not clash and [leg.parsed.hard.destination for leg in planned] == ["Chicago", "Miami"] and not planned[0].travelers

    planned, clash = consensus.legs([
        person("Alex", ["art"], destination="Chicago", start_date="2026-12-15", end_date="2026-12-25"),
        person("Jordan", ["food"], destination="Chicago", start_date="2026-12-20", end_date="2026-12-28"),
    ])
    hard = planned[0].parsed.hard
    assert not clash and len(planned) == 1 and planned[0].parsed.soft == ["art", "food"]
    assert (hard.start_date, hard.end_date, hard.trip_days) == ("2026-12-20", "2026-12-25", 6)
    assert planned[0].travelers == [("Alex", ["art"]), ("Jordan", ["food"])]

    # NYC and New York City are one city.
    assert not consensus.legs([person("Alex", destination="NYC"), person("Jordan", destination="New York City")])[1]
    for one, two, words in [
        (dict(destination="Chicago"), dict(destination="Miami"), ("Chicago", "Miami", "ask for one trip")),
        (dict(month=1), dict(month=6), ("January", "June")),
        (dict(min_temp_c=20), dict(max_temp_c=10), ("temperatures",)),
        (dict(start_date="2026-12-01", end_date="2026-12-03"), dict(start_date="2026-12-10", end_date="2026-12-12"), ("do not overlap",)),
    ]:
        planned, clash = consensus.legs([person("Alex", **one), person("Jordan", **two)])
        assert planned == [] and all(word in clash for word in words), clash

    # The next city starts the day the last one ends, or the day after.
    stay = lambda start, end: Constraints(start_date=start, end_date=end)
    first = ("Chicago", stay("2026-12-20", "2026-12-22"))
    assert consensus.date_problem([first, ("Miami", stay("2026-12-22", "2026-12-24"))]) == ""
    assert consensus.date_problem([first, ("Miami", stay("2026-12-23", "2026-12-24"))]) == ""
    assert "gap" in consensus.date_problem([first, ("Miami", stay("2026-12-24", "2026-12-26"))])
    assert "overlap" in consensus.date_problem([first, ("Miami", stay("2026-12-21", "2026-12-26"))])
    assert consensus.date_problem([first, ("Miami", Constraints())]) == ""

    reason = consensus.no_city_reason(consensus.Leg(ParsedRequest(hard=Constraints(cost_level_max=1, month=1, min_temp_c=18))))
    assert "a cheap city" in reason and "18 °C" in reason and "January" in reason
    assert "nothing to plan from" in consensus.no_city_reason(consensus.Leg(ParsedRequest()))


def check_weather():
    """The forecast as far as it reaches, then the same days in past years."""
    asked = {}

    def forecast(lat, lon, first, last):
        asked["forecast"] = (first, last)
        return [DailyForecast(date=first, weather_code=61, high_c=8, low_c=3, precipitation_probability=70)]

    def past_weather(lat, lon, first, last):
        asked["past"] = (first.isoformat(), last.isoformat())
        return [PastDay(date="2025-12-25", high_c=10, low_c=2, rain_mm=0), PastDay(date="2024-12-25", high_c=14, low_c=4, rain_mm=5)]

    with swap(agents, date=on(2026, 12, 9), forecast=forecast, past_weather=past_weather):
        lines = agents.weather_lines("Madrid", date(2026, 12, 20), date(2026, 12, 28))
        assert asked == {"forecast": ("2026-12-20", "2026-12-24"), "past": ("2026-12-25", "2026-12-28")}
        assert lines[0].startswith("Forecast 2026-12-20")
        assert "no forecast yet for Dec 25 to Dec 28" in lines[1] and "highs averaged 12 °C (10 to 14)" in lines[1]
        assert "rained on 50% of days" in lines[1]
        asked.clear()
        agents.weather_lines("Madrid", date(2027, 3, 1), date(2027, 3, 3))
        assert list(asked) == ["past"]
        # Only a month: that month, the next time it comes around.
        assert agents._trip_days(Constraints(month=3)) == (date(2027, 3, 1), date(2027, 3, 31))
        assert agents._trip_days(Constraints(month=12)) == (date(2026, 12, 9), date(2026, 12, 31))
        assert agents._trip_days(Constraints()) is None

    # Past years only use years that are over for those days, and Feb 29 falls back to Feb 28.
    spans = []

    def get(url, params, **_):
        spans.append((params["start_date"], params["end_date"]))
        daily = {"time": ["d"], "temperature_2m_max": [1], "temperature_2m_min": [0], "precipitation_sum": [0]}
        return SimpleNamespace(ok=True, json=lambda: {"daily": daily})

    with swap(live, requests=SimpleNamespace(get=get), date=on(2026, 12, 9)):
        live.past_weather(0, 0, date(2027, 12, 30), date(2028, 1, 2))
        assert spans[0] == ("2025-12-30", "2026-01-02") and len(spans) == live.PAST_YEARS
    assert live._years_back(date(2028, 2, 29), 1) == date(2027, 2, 28)


def check_budget():
    """Hotel prices are for the trip's own dates, or there are none."""
    asked = []
    rates = [HotelStay(name="Motel 6", nightly=89.0, currency="USD"), HotelStay(name="The Joule", nightly=310.0, currency="USD")]
    with swap(agents, stays=lambda city, start, end: (asked.append((start, end)), rates)[1]):
        priced = agents.budget(trip("Dallas"))
        assert asked == [("2026-12-15", "2026-12-17")]
        assert "from Motel 6 at $89.00 a night to The Joule at $310.00 a night" in priced.checks[0]
        assert priced.itinerary == trip("Dallas").itinerary
        # Checkout is the day the next city starts. One day still needs one night.
        agents.budget(trip().model_copy(update={"leave_date": "2026-12-18"}))
        agents.budget(trip(end_date="2026-12-15"))
        assert asked[1:] == [("2026-12-15", "2026-12-18"), ("2026-12-15", "2026-12-16")]
        assert "need exact dates" in agents.budget(trip(start_date=None, end_date=None, month=12)).checks[0]
        assert len(asked) == 3

    def none_left(city, start, end):
        raise RuntimeError("LiteAPI has no rates")

    with swap(agents, stays=none_left):
        assert agents.budget(trip()).checks == ["No hotel prices for 2026-12-15 to 2026-12-17: LiteAPI has no rates"]


def check_map():
    """Search like the Maps search bar, and let Groq pick the place."""
    sent = []

    def post(url, headers, json, timeout):
        sent.append(json["input"])
        hits = [{"placePrediction": {"placeId": "x", "text": {"text": "Crandon Park Beach, Key Biscayne"}}}]
        return SimpleNamespace(ok=True, json=lambda: {"suggestions": hits} if json["input"] == "Crandon Park" else {})

    with swap(live, requests=SimpleNamespace(post=post), _key=lambda name: "k"):
        assert live.suggestions("Crandon Park Beaches", "Miami") == [Suggestion(id="x", text="Crandon Park Beach, Key Biscayne")]
        assert sent == ["Crandon Park Beaches", "Crandon Park"]  # a shorter search when nothing comes up

    options = {"Prado": [Suggestion(id="1", text="Prado Cafe"), Suggestion(id="2", text="Museo del Prado")], "Gone": []}
    picks = lambda system, content, schema: schema(picks=[{"place": 1, "option": 2}, {"place": 2, "option": 1}])
    with swap(travel, suggestions=lambda name, city: options[name], structured=picks):
        found = travel.find_on_map(["Prado", "Gone"], "Madrid")
    assert found["Prado"].id == "2" and found["Gone"] is None  # an option that was not offered counts as none


def check_routes():
    """Every mode is asked for, sorted fastest first. Transit is timed for the trip day."""
    sent = []
    fare = {"transitFare": {"currencyCode": "USD", "units": "2", "nanos": 500000000}}
    replies = {
        "WALK": {"routes": [{"duration": "1500s"}]},
        "TRANSIT": {"routes": [{"duration": "840s", "travelAdvisory": fare}]},
        "BICYCLE": {},
        "DRIVE": {"routes": [{"duration": "420s"}]},
    }

    def post(url, headers, json, timeout):
        sent.append(json)
        return SimpleNamespace(ok=True, json=lambda: replies[json["travelMode"]])

    here, there = {"placeId": "a"}, {"placeId": "b"}
    with swap(live, requests=SimpleNamespace(post=post), _key=lambda name: "k", date=on(2026, 12, 9)):
        ways = live.routes(here, there, "2026-12-20", lon=-87.6)
        assert [(way.mode, way.minutes) for way in ways] == [("DRIVE", 7), ("TRANSIT", 14), ("WALK", 25)]
        assert {body["travelMode"] for body in sent} == {"DRIVE", "TRANSIT", "BICYCLE", "WALK"}
        assert [body.get("departureTime") for body in sent if body["travelMode"] == "TRANSIT"] == ["2026-12-20T18:00:00Z"]
        assert all("departureTime" not in body for body in sent if body["travelMode"] != "TRANSIT")
        # Past Google's timetables, the next same weekday stands in: Aug 2, 2027 is a Monday, and so is Dec 14, 2026.
        assert live._midday("2027-08-02", 0).startswith("2026-12-14")
    assert travel._ways(ways) == "car 7 min, public transport 14 min (2.50 USD), walk 25 min"

    asked = []
    found = [("Prado", 1, Suggestion(id="1", text="")), ("Retiro", 1, Suggestion(id="2", text="")), ("Rastro", 2, Suggestion(id="3", text=""))]
    with swap(travel, routes=lambda a, b, day, lon: (asked.append((a["placeId"], b["placeId"], day)), ways)[1]):
        lines = travel.around(found, "Madrid", trip().parsed.hard)
    # Only between stops of the same day, on that day.
    assert asked == [("1", "2", "2026-12-15")]
    assert lines == ["Day 1 (Tue Dec 15)", "- Prado to Retiro: car 7 min, public transport 14 min (2.50 USD), walk 25 min"]


def check_between():
    """Between cities: flights, trains, and buses from the web plus Google's driving time, fastest first."""
    ways = [dict(mode="car", minutes=800), dict(mode="train", minutes=1212, fare="$40-290", source="https://www.rail.com/x"),
            dict(mode="flight", minutes=136, fare="$85-260", source="https://air.com")]
    google = lambda a, b, day, modes, lon: [RouteTime(mode="DRIVE", minutes=720)]
    web = dict(ways_between=lambda a, b: "pages", structured=lambda system, content, schema: schema(ways=ways))
    with swap(travel, routes=google, **web):
        lines = travel.between("Chicago", "New York City", "2026-12-23")
    assert lines == [
        "Getting from Chicago to New York City on Wed Dec 23:",
        "- flight: 2 h 16 min in the air, typically $85-260 (air.com)",
        "- car: 12 h (Google Maps)",
        "- train: 20 h 12 min, typically $40-290 (rail.com)",
    ]

    def down(*_, **__):
        raise RuntimeError("Google Routes returned 403")

    with swap(travel, routes=down, **web):  # Google down: the web's driving time stays
        assert "- car: 13 h 20 min" in travel.between("Chicago", "New York City", None)
    with swap(travel, routes=down, ways_between=down):
        lines = travel.between("Chicago", "New York City", None)
        assert "No travel times were found" in lines[1] and "could not be looked up" in lines[2]


def check_verify():
    """verify never changes the plan. A failed check becomes a finding."""
    place = Suggestion(id="1", text="Museo del Prado")
    with swap(agents, find_on_map=lambda names, city: {"Prado": place}, around=lambda *_: ["times"], weather_lines=lambda *_: ["sunny"]):
        checked = agents.verify(trip())
    assert checked.itinerary == trip().itinerary and checked.around == ["times"] and checked.checks == ["sunny"]
    with swap(agents, find_on_map=lambda names, city: {"Prado": None}, around=lambda *_: [], weather_lines=lambda *_: []):
        assert agents.verify(trip()).checks == ["Google Maps has no match for Prado."]

    def down(names, city):
        raise requests.ConnectionError("offline")

    with swap(agents, find_on_map=down, weather_lines=lambda *_: ["sunny"]):
        checked = agents.verify(trip())
        assert checked.checks == ["sunny"]
        assert "travel times could not be checked on Google Maps: offline" in orchestrate.show([checked])  # said under the plan itself

    seen = {}
    with swap(agents, say=lambda system, content: seen.update(prompt=content) or "Keep it?"):
        assert agents.closing([checked], event="storm on Wednesday") == "Keep it?"
        assert "What changed: storm on Wednesday" in seen["prompt"] and "- sunny" in seen["prompt"]
        agents.closing([checked, checked])
        assert "This is a new plan." in seen["prompt"] and seen["prompt"].count("Plan for Madrid") == 2


def check_disrupt():
    seen = {}

    def covered(write, wishes, city, chunks):
        seen.update(wishes=wishes, chunks=[chunk.name for chunk in chunks])
        return write(chunks, []), []

    def structured(system, content, schema):
        seen.update(prompt=content)
        return Plan(itinerary="Madrid\n\nnew plan", stops=[Stop(name="Retiro")])

    def balanced(wishes, city, k):
        seen.update(queries=wishes)
        return [passage("Retiro"), passage("Prado")]

    def change(text, **fields):
        return agents.disrupt(trip().model_copy(update={"event": text, "change": Message(kind="change", what=text, **fields)}))

    fakes = dict(write_covered=covered, structured=structured, balanced=balanced, weather_lines=lambda city, a, b: [f"weather {a} to {b}"])
    with swap(agents, **fakes):
        moved = change("move", change_type="dates", new_start_date="2026-12-30", new_end_date="2027-01-02")
        assert (moved.parsed.hard.start_date, moved.parsed.hard.trip_days) == ("2026-12-30", 4)
        assert seen["queries"] == ["art"]  # "move" is not something to search for
        assert "Day 4 (Sat Jan 2)" in seen["prompt"] and "weather 2026-12-30 to 2027-01-02" in seen["prompt"]
        assert change("4 days", change_type="dates", new_trip_days=4).parsed.hard.end_date == "2026-12-18"
        # Every wish keeps its own search next to the change. Weather brings indoor places.
        change("storm", change_type="weather", dates=["2026-12-16"])
        assert "indoor museum" in seen["queries"][0] and seen["queries"][1:] == ["art"] and seen["wishes"] == ["art"]
        # What the traveler adds has to be covered too.
        change("more historic places", change_type="other")
        assert seen["wishes"] == ["more historic places", "art"]
        with swap(agents, find_on_map=lambda names, city: {"Prado": Suggestion(id="1", text="Museo del Prado")}, weekly_hours=lambda _: ["Monday: Closed"]):
            change("Prado closed", change_type="closure", stops=["Prado"])
        assert seen["chunks"] == ["Retiro"] and "Opening hours for Museo del Prado: Monday: Closed." in seen["prompt"]


class Script(FakeMessagesListChatModel):
    """A chat model that replies from a list and remembers what it was sent."""

    seen: list = []

    def bind_tools(self, tools, **_):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(messages)
        result = super()._generate(messages, *args, **kwargs)
        # Every reply is a new message, even when the list starts over.
        result.generations[0].message = result.generations[0].message.model_copy(update={"id": None})
        return result


def check_tools():
    """The lookups Groq can call. A failed lookup comes back as text, so Groq can say so."""
    stays = [{"city": city, "first_day": first, "last_day": "2026-12-21"} for city, first in (("NYC", "2026-12-20"), ("Miami", "2026-12-22"), ("Paris", "2026-12-20"))]
    with swap(tools, weather_lines=lambda city, a, b: [f"{a} to {b}"]):
        nyc, miami, paris = tools.weather.invoke({"stays": stays}).split("\n")
    assert nyc == "NYC: 2026-12-20 to 2026-12-21" and miami == "Miami: 2026-12-21 to 2026-12-22" and "not one of the cities" in paris
    with swap(tools, hours_lines=lambda stops, city: [f"{stops[0]} in {city}: closed"]):
        assert tools.opening_hours.invoke({"place": "Prado", "city": "Madrid"}) == "Prado in Madrid: closed"

    travel_time = lambda **ends: tools.travel_time.invoke(ends)
    with swap(tools, between=lambda a, b, day: [f"{a} to {b} on {day}"]):
        assert travel_time(start="Chicago", end="NYC", day="2026-12-23") == "Chicago to New York City on 2026-12-23"
    here = Suggestion(id="1", text="Museo del Prado")
    asked = []
    around = lambda found, city, hard: (asked.append((found, hard.start_date)), ["- Prado to Retiro: car 5 min"])[1]
    with swap(tools, find_on_map=lambda names, city: dict.fromkeys(names, here), around=around):
        assert travel_time(start="Prado", end="Retiro", city="Madrid", day="2026-12-23") == "- Prado to Retiro: car 5 min"
        assert asked == [([("Prado", 1, here), ("Retiro", 1, here)], "2026-12-23")]
    with swap(tools, find_on_map=lambda names, city: {"Prado": here, "Gone": None}):
        assert travel_time(start="Prado", end="Gone", city="Madrid") == "Google Maps has no match for Gone."

    def down(names, city):
        raise requests.ConnectionError("offline")

    with swap(tools, find_on_map=down):
        assert "check failed: offline" in travel_time(start="Prado", end="Retiro", city="Madrid")


def check_question():
    """Groq picks the tool, the agent runs it, and the answer is written from what came back."""
    call = {"name": "weather", "args": {"stays": [{"city": "Miami", "first_day": "2026-12-18", "last_day": "2026-12-20"}]}, "id": "1"}
    script = Script(responses=[AIMessage("", tool_calls=[call]), AIMessage("Sunny in Miami.")])
    both = [trip().model_copy(update={"around": ["- Prado to Retiro: car 5 min"]}), trip("Miami", start_date="2026-12-18", end_date="2026-12-20")]
    with swap(tools, model=lambda: script, weather_lines=lambda city, a, b: ["sunny"]):
        assert tools.answer_question("weather in Miami?", both, "You: hi") == "Sunny in Miami."
    first, second = script.seen
    for known in ("Madrid 2026-12-15 to 2026-12-17, then Miami 2026-12-18", "Prado to Retiro: car 5 min", "You: hi", "Question: weather in Miami?"):
        assert known in first[-1].content
    assert second[-1].content == "Miami: sunny"

    # Arguments Groq gets wrong go back to it instead of ending the chat, and it cannot go round forever.
    bad = {"name": "weather", "args": {"stays": [{"city": "Miami", "first_day": "soon", "last_day": "later"}]}, "id": "1"}
    script = Script(responses=[AIMessage("", tool_calls=[bad]), AIMessage("Which days?")])
    with swap(tools, model=lambda: script):
        assert tools.answer_question("weather?", []) == "Which days?" and "first_day" in script.seen[1][-1].content
    with swap(tools, model=lambda: Script(responses=[AIMessage("", tool_calls=[call])]), weather_lines=lambda *_: ["sunny"]):
        try:
            tools.answer_question("weather?", [])
        except GraphRecursionError:
            pass
        else:
            raise AssertionError("no limit on lookups")


def check_chat():
    """The whole graph, with fake Groq and lookups: plan, propose, approve, go back, refuse, fail, and reopen an old chat."""
    contexts, replies, seen = [], [], {}

    def parse_message(text, context):
        contexts.append(context)
        return replies.pop(0)

    def disrupt(one):
        seen.update(context=one.context, checks=one.checks)
        return one.model_copy(update={"itinerary": "Madrid\n\nReina Sofia.\n\nChanged:\n- Moved the Prado."})

    fakes = dict(
        parse_message=parse_message, disrupt=disrupt, budget=lambda one: one,
        verify=lambda one: one.model_copy(update={"checks": ["sunny"]}),
        between=lambda a, b, day: [f"{a} to {b} on {day}"], closing=lambda trips, event="": "Keep it?" if event else "All good.",
        plan=lambda text: ([], "No city fits.") if "nowhere" in text else ([trip()], ""),
        answer_question=lambda text, trips, history: f"{len(trips)} trip, {history.count('You:')} earlier",
    )
    names = iter(["one.jsonl", "two.jsonl"])
    with (tempfile.TemporaryDirectory() as folder, swap(chats, FOLDER=Path(folder), new_file=lambda: Path(folder) / next(names)),
          swap(orchestrate, GRAPH=orchestrate.build(), **fakes)):

        def send(text, thread="first", **message):
            replies.append(Message(**message))
            return orchestrate.respond(text, thread)

        def state(thread="first"):
            return orchestrate.GRAPH.get_state({"configurable": {"thread_id": thread}})

        assert send("hi", kind="other", reply="Hello!") == "Hello!" and contexts[-1].startswith("Current trip: none")
        assert send("Madrid", kind="new_trip") == "Madrid\n\nDay 1 (Tue Dec 15). Prado.\n\nAll good."
        assert not state().interrupts
        storm = dict(kind="change", change_type="weather", what="storm")
        reply = send("storm", **storm)
        assert "Asked for: Madrid: art" in contexts[-1]
        assert "Moved the Prado" in reply and reply.endswith("Keep it?")
        # The graph is paused with the proposal, and the saved plan is untouched. The findings live on between messages.
        assert state().interrupts and "Prado." in state().values["trips"][0].itinerary and seen["checks"] == ["sunny"]
        # A question does not settle the proposal. A second change builds on it, and both plans reach Groq.
        assert send("weather?", kind="question") == "1 trip, 3 earlier" and state().interrupts
        send("keep Day 1", **storm)
        assert "Saved plan (before the waiting proposal):" in contexts[-1] and "(showed a proposal) Keep it?" in contexts[-1]
        send("no", kind="reject")
        assert state().values["proposal"] == [] and not state().interrupts and "Prado." in state().values["trips"][0].itinerary
        send("storm", **storm)

        # Groq fails in the middle of a message: the proposal is still there for the next one.
        with swap(orchestrate, parse_message=lambda text, context: 1 / 0):
            try:
                orchestrate.respond("yes", "first")
            except ZeroDivisionError:
                pass
        assert send("yes", kind="approve", reply="Saved.") == "Saved."
        assert state().values["proposal"] == [] and state().values["trips"][0].itinerary == "Madrid\n\nReina Sofia."  # without the Changed list

        # A request that cannot be planned leaves the current plan alone, on disk too.
        one = Path(folder) / "one.jsonl"
        assert send("nowhere", kind="new_trip") == "No city fits." and state().values["trips"][0].itinerary == "Madrid\n\nReina Sofia."
        assert chats.decided(one)[-1][1][0].itinerary == "Madrid\n\nReina Sofia."
        assert '"checks"' not in one.read_text(encoding="utf-8") and '"context"' not in one.read_text(encoding="utf-8")

        send("go back", kind="change", change_type="other", what="go back", version=1)
        assert '1. Madrid 2026-12-15 to 2026-12-17, from "Madrid, art"' in contexts[-1]
        assert "Earlier version 1" in seen["context"] and "Day 1 (Tue Dec 15). Prado." in seen["context"]
        assert [entry["you"] for entry in chats.read(one)][:3] == ["hi", "Madrid", "storm"]

        # A new chat finds the old one, latest plan first, and carries on in its file.
        asked = []

        def structured(system, content, schema):
            asked.append(content)
            return schema(plan=1, reply="Your Madrid trip.") if "15). Prado." in content else schema()

        with swap(chats, structured=lambda *_: chats.Found()):
            assert "None of your earlier chats" in send("open my Rome trip", "second", kind="recall")
        assert not state("second").values.get("trips")
        with swap(chats, structured=structured):
            reply = send("open my Prado trip", "second", kind="recall")
        assert "Reina Sofia" in asked[0] and "15). Prado." not in asked[0] and len(asked) == 2
        assert state("second").values["file"] == one and "Prado" in reply and reply.endswith("Your Madrid trip.")
        # Every city of a long plan is described, not only the first one.
        long = [trip("Chicago", "x" * 5000), trip("Miami", "Miami\n\nBeach.")]
        assert "then Miami 2026-12-15" in chats._about(one, ("", long)) and "Beach." in chats._about(one, ("", long))


def check_cities():
    """Several cities: one plan each, linked dates, and a change that pushes the later cities along."""
    parts = [person("", ["art"], destination="Chicago", start_date="2026-12-20", end_date="2026-12-22"),
             person("", ["food"], destination="Miami", start_date="2026-12-23", end_date="2026-12-25")]
    fakes = dict(
        parse_request=lambda text: Request(parts=parts), verify=lambda one: one, budget=lambda one: one,
        between=lambda a, b, day: [f"{a} to {b} on {day}"],
        retrieve=lambda parsed, k, visited: (parsed.hard.destination, [passage("x")]),
        write_covered=lambda write, wishes, city, chunks: (Plan(itinerary=f"{city} plan"), []),
        disrupt=lambda one: one.model_copy(update={"parsed": agents._moved(one.parsed, one.change)}),
    )
    with tempfile.TemporaryDirectory() as folder, swap(chats, FOLDER=Path(folder)), swap(orchestrate, **fakes):
        drafts, problem = orchestrate.plan("Chicago then Miami")
        trips = orchestrate.connect(drafts, [0, 1])
        assert not problem and [one.leave_date for one in trips] == ["2026-12-23", None]
        assert orchestrate.show(trips) == "Chicago plan\n\nChicago to Miami on 2026-12-23\n\nMiami plan"

        def revise(text, message, trips=trips):
            return orchestrate.connect(*orchestrate.revise(orchestrate.Chat(file=Path(folder) / "x.jsonl", text=text, message=message, trips=trips)))

        longer = Message(kind="change", change_type="dates", city="Chicago", what="a day longer", new_end_date="2026-12-23")
        revised = revise("a day longer in Chicago", longer)
        assert [(one.parsed.hard.start_date, one.parsed.hard.end_date) for one in revised] == [("2026-12-20", "2026-12-23"), ("2026-12-24", "2026-12-26")]
        assert revised[0].leave_date == "2026-12-24" and revised[1].arrive == ["Chicago to Miami on 2026-12-24"]
        # Only the second city changes: the first one stays exactly as it was.
        food = Message(kind="change", change_type="other", city="Miami", what="more food")
        assert revise("more food in Miami", food)[0] == trips[0]
        # One message changes both cities. Miami moves with Chicago and gets shorter, or moves and gets more food.
        stays = lambda trips: [(one.parsed.hard.start_date, one.parsed.hard.end_date) for one in trips]
        shorter = Change(change_type="dates", city="Miami", what="a day less", new_start_date="2026-12-23", new_end_date="2026-12-24")
        swapped = revise("one more day in Chicago, one less in Miami", longer.model_copy(update={"more": [shorter]}))
        assert stays(swapped) == [("2026-12-20", "2026-12-23"), ("2026-12-24", "2026-12-25")]
        by_length = shorter.model_copy(update={"new_start_date": None, "new_end_date": None, "new_trip_days": 2})
        assert stays(revise("x", longer.model_copy(update={"more": [by_length]}))) == stays(swapped)
        both = revise("x", longer.model_copy(update={"more": [Change(change_type="other", city="Miami", what="more food")]}))
        assert stays(both)[1] == ("2026-12-24", "2026-12-26") and both[1].change.what == "more food"
        assert both[0].change.what == "a day longer" and both[0].change.more == []  # each city only sees its own part
        # A first day the traveler gives is kept, and the gap it leaves is pointed out.
        later = shorter.model_copy(update={"new_start_date": "2026-12-28", "new_end_date": "2026-12-29"})
        gap = revise("x", longer.model_copy(update={"more": [later]}))
        assert stays(gap)[1] == ("2026-12-28", "2026-12-29") and "gap" in gap[0].checks[-1]
        # The list can be in any order.
        backwards = Message(kind="change", **shorter.model_dump()).model_copy(update={"more": [Change(**longer.model_dump(include=set(Change.model_fields)))]})
        assert stays(revise("x", backwards)) == stays(swapped)
        # Three cities: the third stays put when the first two even out.
        third = trip("Denver", start_date="2026-12-26", end_date="2026-12-27")
        three = revise("x", longer.model_copy(update={"more": [shorter]}), [*trips, third])
        assert stays(three)[2] == ("2026-12-26", "2026-12-27")
        # Not clear which city: nothing changes, and Groq's question is the reply.
        assert revise("more food", food.model_copy(update={"city": None})) == []


def check_groq():
    """A used-up limit reads as a plain sentence, and any other Groq error is one the live lookups can carry on from."""

    def failing(kind, status, text):
        def invoke(_):
            raise kind(text, response=httpx.Response(status, request=httpx.Request("POST", "https://groq.test")), body=None)

        return lambda **_: SimpleNamespace(invoke=invoke, with_structured_output=lambda *_, **__: RunnableLambda(invoke))

    for kind, status, text, said in (
        (groq.RateLimitError, 429, "tokens per day", "Groq's free limit is used up"),
        (BadRequestError, 400, "Failed to validate JSON", "Groq could not answer: Failed to validate JSON"),
    ):
        with swap(groq, model=failing(kind, status, text)):
            for call in (lambda: groq.say("system", "hi"), lambda: groq.structured("system", "hi", Plan)):
                try:
                    call()
                except travel.LOOKUP_ERRORS as error:
                    assert str(error).startswith(said)
                else:
                    raise AssertionError("the error went unnoticed")
    with swap(groq, model=lambda: Script(responses=[AIMessage(" Hello. ")])):
        assert groq.say("system", "hi") == "Hello."

    # A structured reply that ran out of room is asked for once more, with more of it.
    works = SimpleNamespace(with_structured_output=lambda *_, **__: RunnableLambda(lambda _: Plan(itinerary="Madrid", stops=[])))
    cut_off = failing(BadRequestError, 400, "empty")
    with swap(groq, model=lambda **options: works if options == {"max_tokens": groq.MORE_ROOM} else cut_off()):
        assert groq.structured("system", "hi", Plan).itinerary == "Madrid"


def check_climate_retry():
    """monthly_climate waits out Open-Meteo's per-minute limit instead of failing."""
    import core.destinations as destinations

    days = [f"2020-{month:02d}-01" for month in range(1, 13)]
    ok = SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                         json=lambda: {"daily": {"time": days, "temperature_2m_mean": [1.0] * 12, "precipitation_sum": [2.0] * 12}})
    limited = SimpleNamespace(status_code=429)
    answers, waits = iter([limited, limited, ok]), []
    with swap(destinations, _archive=lambda lat, lon: next(answers), time=SimpleNamespace(sleep=waits.append)):
        averages = destinations.monthly_climate(40.4, -3.7)
    assert waits == [61, 61] and averages["temp_1"] == 1.0 and averages["rain_12"] == 2.0


if __name__ == "__main__":
    checks = [value for name, value in list(globals().items()) if name.startswith("check_")]
    for check in checks:
        check()
        print(f"[ok] {check.__name__}", flush=True)
    print("all checks passed")
