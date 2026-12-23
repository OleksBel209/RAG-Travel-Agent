"""Agent steps the chat calls on one city's plan.

verify, budget, and disrupt take a Trip and return a Trip. answer_question and
closing return what the traveler reads.
"""

from calendar import monthrange
from datetime import date, timedelta

from core.contract import Constraints, Message, ParsedRequest, Plan, Trip
from core.places import find_city
from planner.answer import EXTRA, MAX_PASSAGES, passage_count, passages_text, plan_days, write_covered
from planner.groq import say, structured
from planner.live import PAST_YEARS, forecast, past_weather, stays, weekly_hours
from planner.retrieve import balanced
from planner.travel import LOOKUP_ERRORS, around, between, find_on_map

# Open-Meteo forecasts today plus 15 days and refuses any request that reaches past that.
FORECAST_DAYS = 16
# Extra search words, so replacements fit the problem.
NEEDS = {
    "weather": "indoor museum gallery market",
    "closure": "things to do",
    "delay": "short visit nearby",
}
# Open-Meteo weather codes (WMO), highest code in each group.
SKY = (
    (0, "clear"),
    (3, "cloudy"),
    (48, "fog"),
    (57, "drizzle"),
    (67, "rain"),
    (77, "snow"),
    (82, "rain showers"),
    (86, "snow showers"),
    (99, "thunderstorm"),
)

REWRITE_PROMPT = """You revise a trip plan after something changed. Reply with the structured object only: the revised plan as itinerary, and the stops it names.

Keep the destination, written exactly as given.
Keep every stop from the current plan unless the change makes it impossible. Move a stop to another day before you drop it.
Keep about 2 to 4 stops a day, unless the original request, the current plan, or the change asks for more. Then keep that many. You may note a packed day, but do not cut stops for it.
Rework as many days as the change needs, including all of them.
The change may also be about other cities. They have their own plans. Work in only the part under "Read as".
The conversation so far shows what the traveler has said and been shown. If the change refers back to it, such as "keep Day 3 as it was", use the saved plan or the conversation. Do not guess.
If an earlier version is given, the traveler is going back to it. Start from that version instead of the current plan: keep its stops as they were, and apply anything else the traveler asked for. Its stops are not suggestions.
If days are listed, write every listed day, in order, and start each with its label exactly as given. If no days are listed, keep the plan's shape: a list of stops stays a list of stops.
A stop that is in neither the current plan nor a given earlier version may come only from a passage. Start every such stop with "Suggestion:", including stops on days the change adds, so the traveler can say no.
Name the place itself, taken from the passage's text. A passage's title is often a neighborhood, which is not a place to eat or visit.
The plan still has to cover the traveler's wishes. When the change adds a wish, add at least one stop for it.
Put stops in the same part of the city on the same day when the passages say where they are. Never say how to get from one stop to the next, how far it is, or how long it takes: not "walk to" or "nearby". Those times are looked up on a map and shown below the plan.
Never add any other stop that is in neither the current plan, a given earlier version, nor a passage.
Use the facts to decide what moves: the forecast, past years' weather, and opening hours. Do not state a fact that is not in the facts, the plan, or a passage.
If the facts say some days have no forecast yet, tell the traveler in one short line that those days go by past years' weather.
If a day has nothing left and no passage fits it, write "Open day: no stop planned."
End the itinerary with a line "Changed:" and then one short line per change, each saying why.

Stops
- List every place the revised itinerary tells the visitor to go, in the order it visits them, spelled as in the itinerary, without a "Suggestion:" label.
- day is the number of the day the place is on. Use 1 when the itinerary has no days.
- Places to eat are stops too. Do not list the destination city or generic words such as lunch, and nothing from the "Changed:" lines alone.

Itinerary shape with days:
Destination name

Day 1 (Mon Dec 15). A sentence or two per stop, in an order a visitor can follow.
Day 2 (Tue Dec 16). A stop from the current plan. Suggestion: a new stop from a passage, with a sentence or two.

Changed:
- Moved the Prado to Day 2 because of the storm on Dec 17.
- Suggested the new stop on Day 2 because ...

Itinerary shape without days:
Destination name

- Stop name: one sentence a visitor can follow.
- Another stop: one sentence.
- Suggestion: a new stop from a passage: one sentence.

Changed:
- Moved the Prado to Day 2 because of the storm on Dec 17.
"""

ANSWER_PROMPT = """You answer a traveler's question about the weather, a place's opening hours, or how long it takes to get somewhere. Reply with the answer only, in one to three short sentences, or up to two per city when it is about several. For travel times, give every way in the facts, in the same order.

Use only the facts given. Never state weather, hours, times, or anything else about a place that is not in the facts.
If the facts say some days have no forecast yet, say so, and give what past years were like.
If a check failed or found nothing, say so plainly.
If there are no facts, say what is missing, such as which city or which days, and ask for it.
"""

CLOSING_PROMPT = """You write the short paragraph a traveler reads right below their trip plan. Reply with the paragraph only: two to five plain, friendly sentences.

Use only the plan, what changed, and the findings. Never state a fact that is not in them.
Always say what weather to expect when the findings have it. When it comes from past years, say that there is no forecast for these dates yet and that this is what past years were like.
Then name one hotel from the findings that fits what they asked for, with its price exactly as written there: the cheapest one unless they want something nice. Never average, round, or estimate a price. When the findings have no hotel prices, say why.
Only when a finding says so: name the wish the guides have no stop for, and name the stop Google Maps has no match for. When no finding says it, every wish is covered, so say nothing about it.
Travel times are already shown under the plan. Do not repeat them, the stops, or the plan.
If a check failed, say in plain words what could not be checked.
If a revised plan is waiting for an answer, first say in a few words what changed, then end by asking whether to keep this version.
"""


def verify(trip: Trip) -> Trip:
    """Check the plan: find each stop on Google Maps, time the way from stop to stop, and look up the weather.

    It never changes the plan. Travel times go in trip.around, shown with the
    plan. Everything else goes in trip.checks for the closing paragraph.
    """
    checks, times = [], []
    try:
        on_map = find_on_map([stop.name for stop in trip.stops], trip.destination) if trip.stops else {}
        found = [(stop.name, stop.day, on_map[stop.name]) for stop in trip.stops if on_map[stop.name]]
        checks.extend(f"Google Maps has no match for {name}." for name, place in on_map.items() if place is None)
        times = around(found, trip.destination, trip.parsed.hard)
    except LOOKUP_ERRORS as error:
        # Shown under the plan as it is. Left to the closing paragraph, it turned into claims about single stops.
        times = [f"- The stops and travel times could not be checked on Google Maps: {error}"]
    days = _trip_days(trip.parsed.hard)
    if days:
        checks.extend(_weather(trip.destination, *days))
    return trip.model_copy(update={"around": times, "checks": [*trip.checks, *checks]})


def budget(trip: Trip) -> Trip:
    """Add hotel prices for the trip's own dates to trip.checks. Without dates there is no price, and it says so."""
    hard = trip.parsed.hard
    if not hard.start_date:
        return _noted(trip, "No hotel prices: they need exact dates, and the trip has none yet.")
    check_in = date.fromisoformat(hard.start_date)
    check_out = date.fromisoformat(trip.leave_date or hard.end_date or hard.start_date)
    # A trip of one day still needs one night.
    check_out = max(check_out, check_in + timedelta(days=1))
    dates = f"{check_in.isoformat()} to {check_out.isoformat()}"
    try:
        ranked = stays(trip.destination, check_in.isoformat(), check_out.isoformat())
    except LOOKUP_ERRORS as error:
        return _noted(trip, f"No hotel prices for {dates}: {error}")
    cheap, dear = ranked[0], ranked[-1]
    line = f"Hotels in {trip.destination}, {dates}: from {cheap.name} at ${cheap.nightly:.2f} a night"
    if dear.name != cheap.name:
        line += f" to {dear.name} at ${dear.nightly:.2f} a night"
    return _noted(trip, line + ".")


def disrupt(trip: Trip) -> Trip:
    """Revise the plan around trip.change. Returns a proposal. The chat saves it only after a yes.

    New dates or a new length come from the change. Facts come from the weather
    for the affected days and from Google's weekly hours for closed stops.
    Replacements come from the trip's own city, with the change and every wish
    searched on its own. The rewrite is checked against the wishes like a new plan.
    """
    change = trip.change
    parsed = _moved(trip.parsed, change)
    days = plan_days(parsed.hard)
    need = " ".join(part for part in (change.what, NEEDS.get(change.change_type or "", "")) if part)
    # New dates say nothing about what to look for. The current plan used the best passages, so ask for a few more.
    wanted = parsed.soft if change.change_type == "dates" else [need, *parsed.soft]
    chunks = [
        chunk
        for chunk in balanced(wanted, trip.destination, min(MAX_PASSAGES, passage_count(days) + EXTRA))
        if not _about(chunk, change.stops)
    ]
    facts = _facts(trip.destination, change, parsed.hard)

    def write(passages, missing) -> Plan:
        return structured(REWRITE_PROMPT, _rewrite_message(trip, change, days, facts, passages, missing), Plan)

    # "More historic places" is a wish the new plan has to cover. "Storm" is not.
    wishes = [change.what, *parsed.soft] if change.change_type == "other" and change.what and not change.version else parsed.soft
    revised, missing = write_covered(write, wishes, trip.destination, chunks)
    return trip.model_copy(
        update={"parsed": parsed, "itinerary": revised.itinerary, "stops": revised.stops, "checks": not_covered(missing)}
    )


def answer_question(text: str, question: Message, trips: list[Trip]) -> str:
    """Answer a question about weather, opening hours, or travel time from looked-up facts.

    It can be about several cities. One that names no city is about every city
    of the trip. A city of the trip uses the trip's dates or month when the
    question gives no day.
    """
    about = question.per_city()
    if not question.city and question.change_type != "travel" and len(trips) > 1:
        about = [question.model_copy(update={"city": trip.destination}) for trip in trips]
    cities, facts = [], []
    for part in about:
        named = find_city(part.city) or (find_city(part.stops[0]) if part.change_type == "travel" and part.stops else None)
        city = named["name"] if named else part.city or (trips[0].destination if trips else "")
        trip = next((trip for trip in trips if trip.destination == city), None)
        cities.append(city)
        if find_city(city):
            facts.extend(f"{city}: {fact}" for fact in _facts(city, part, trip.parsed.hard if trip else Constraints()))
    if question.change_type == "travel":
        facts.extend(line for one in trips for line in (*one.arrive, *one.around))
    fact_lines = "\n".join(f"- {fact}" for fact in facts) or "(none)"
    return say(
        ANSWER_PROMPT,
        f"Today: {date.today().isoformat()}\n"
        f"City: {', '.join(filter(None, cities)) or 'none named, and there is no current trip'}\n"
        f"Question: {text}\n"
        f"Read as: {question.model_dump_json(exclude_defaults=True)}\n\n"
        f"Facts:\n{fact_lines}",
    )


def closing(trips: list[Trip], event: str = "") -> str:
    """The paragraph below a plan: what the checks found and, for a proposal, what changed and whether to keep it."""
    plans = "\n\n".join(
        f"Plan for {trip.destination}:\n{trip.itinerary}\n\nFindings for {trip.destination}:\n"
        + ("\n".join(f"- {line}" for line in trip.checks) or "(none)")
        for trip in trips
    )
    return say(
        CLOSING_PROMPT,
        f"What the traveler asked for: {trips[0].sentence}\n"
        + (f"This is a revised plan, waiting for a yes or no. What changed: {event}" if event else "This is a new plan.")
        + f"\n\n{plans}",
    )


def not_covered(missing: list[str]) -> list[str]:
    return [f"The guides have no stop for this wish: {wish}." for wish in missing]


def _noted(trip: Trip, line: str) -> Trip:
    print(f"[budget] {line}", flush=True)
    return trip.model_copy(update={"checks": [*trip.checks, line]})


def _moved(parsed: ParsedRequest, change: Message) -> ParsedRequest:
    """The request with the trip's new dates or length, when the change sets them."""
    if not (change.new_start_date or change.new_end_date or change.new_trip_days):
        return parsed
    hard = parsed.hard
    start = change.new_start_date or hard.start_date
    end = change.new_end_date or hard.end_date
    if change.new_trip_days and start and not change.new_end_date:
        # "Make it 4 days" on a dated trip keeps the first day and moves the last.
        end = (date.fromisoformat(start) + timedelta(days=change.new_trip_days - 1)).isoformat()
    month = int(start[5:7]) if start else hard.month
    moved = Constraints.model_validate(
        {
            **hard.model_dump(),
            "start_date": start,
            "end_date": end,
            "trip_days": change.new_trip_days or hard.trip_days,
            "month": month,
        }
    )
    return parsed.model_copy(update={"hard": moved})


def _about(chunk, stops: list[str]) -> bool:
    """Whether a passage is about one of the stops the change took out. The city itself is not a stop."""
    where = f"{chunk.name} {chunk.section}".casefold()
    return any(stop.casefold() in where for stop in stops if not find_city(stop))


def _facts(city: str, change: Message, hard: Constraints) -> list[str]:
    """Live facts for a change or a question: weather for the days, hours for the named stops, and travel time."""
    facts = []
    if change.dates and change.change_type != "dates":
        days = (date.fromisoformat(change.dates[0]), date.fromisoformat(change.dates[-1]))
    else:
        days = _trip_days(hard) if change.change_type in ("weather", "dates") else None
    if days:
        facts.extend(_weather(city, *days))
    if change.change_type == "closure" and change.stops:
        facts.extend(_hours(change.stops, city))
    if change.change_type == "travel" and len(change.stops) == 2:
        facts.extend(_way(change.stops, city, hard))
    return facts


def _way(ends: list[str], city: str, hard: Constraints) -> list[str]:
    """How to get between two cities, or between two places in one city."""
    first, second = (find_city(end) for end in ends)
    if first and second:
        return between(first["name"], second["name"], None)
    try:
        found = find_on_map(ends, city)
        return around([(end, 1, found[end]) for end in ends if found[end]], city, hard)
    except LOOKUP_ERRORS as error:
        return [f"The travel time check failed: {error}"]


def _trip_days(hard: Constraints) -> tuple[date, date] | None:
    """The trip's first and last day. With only a month, that month the next time it comes around."""
    if hard.start_date:
        return date.fromisoformat(hard.start_date), date.fromisoformat(hard.end_date or hard.start_date)
    if not hard.month:
        return None
    today = date.today()
    year = today.year + (hard.month < today.month)
    return max(today, date(year, hard.month, 1)), date(year, hard.month, monthrange(year, hard.month)[1])


def _weather(city: str, first: date, last: date) -> list[str]:
    """The forecast for the days it reaches, and what the same days were like in past years for the rest."""
    home = find_city(city)
    edge = date.today() + timedelta(days=FORECAST_DAYS - 1)
    lines = []
    if first <= edge:
        try:
            rows = forecast(home["lat"], home["lon"], first.isoformat(), min(last, edge).isoformat())
            lines.extend(_forecast_line(row) for row in rows)
        except LOOKUP_ERRORS as error:
            lines.append(f"The forecast check failed: {error}")
    if last > edge:
        start = max(first, edge + timedelta(days=1))
        try:
            lines.append(_past_line(city, start, last, past_weather(home["lat"], home["lon"], start, last)))
        except LOOKUP_ERRORS as error:
            lines.append(f"There is no forecast yet for {_span(start, last)}, and the check of past years failed: {error}")
    return lines


def _past_line(city: str, first: date, last: date, days: list) -> str:
    highs, lows = [day.high_c for day in days], [day.low_c for day in days]
    wet = sum(day.rain_mm >= 1 for day in days)
    return (
        f"There is no forecast yet for {_span(first, last)} in {city}: forecasts reach only {FORECAST_DAYS} days ahead. "
        f"On the same days in the last {PAST_YEARS} years, highs averaged {sum(highs) / len(highs):.0f} °C "
        f"({min(highs):.0f} to {max(highs):.0f}), lows averaged {sum(lows) / len(lows):.0f} °C "
        f"({min(lows):.0f} to {max(lows):.0f}), and it rained on {100 * wet / len(days):.0f}% of days."
    )


def _span(first: date, last: date) -> str:
    return f"{first:%b} {first.day}" + (f" to {last:%b} {last.day}" if last != first else "")


def _forecast_line(day) -> str:
    chance = "unknown" if day.precipitation_probability is None else f"{day.precipitation_probability}%"
    return f"Forecast {day.date}: {_sky(day.weather_code)}, {day.low_c} to {day.high_c} °C, rain chance {chance}."


def _sky(code: int) -> str:
    for top, words in SKY:
        if code <= top:
            return words
    return f"weather code {code}"


def _hours(stops: list[str], city: str) -> list[str]:
    try:
        found = find_on_map(stops, city)
        return [
            f"Opening hours for {place.text}: {'; '.join(weekly_hours(place.id)) or 'not listed'}."
            if place
            else f"Opening hours for {stop}: Google Maps has no match."
            for stop, place in found.items()
        ]
    except LOOKUP_ERRORS as error:
        return [f"The opening hours check failed: {error}"]


def _rewrite_message(trip: Trip, change: Message, days: list[str], facts: list[str], chunks, missing) -> str:
    message = (
        f"Destination: {trip.destination}\n\n"
        f"Original request: {trip.sentence}\n"
        f"Wishes: {', '.join(trip.parsed.soft) or '(none)'}\n\n"
        f"What changed: {trip.event}\n"
        f"Read as: {change.model_dump_json(exclude_defaults=True)}\n\n"
        "Days:\n" + ("\n".join(days) or "(none: keep the plan's shape)") + "\n\n"
        "Facts:\n" + ("\n".join(f"- {fact}" for fact in facts) or "(none)") + "\n\n"
        f"{trip.context or 'Conversation so far: (none)'}\n\n"
        f"Current plan:\n{trip.itinerary}\n\n"
        f"Passages:\n{passages_text(chunks) or '(none)'}"
    )
    if missing:
        message += f"\n\nThe last try left these out. Include at least one stop for each: {', '.join(missing)}"
    return message
