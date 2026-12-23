"""Turn a parsed request into the cities to plan: merge travelers who share a trip, and check that dates line up."""

from calendar import month_name
from dataclasses import dataclass, field
from datetime import date, timedelta

from core.contract import Constraints, ParsedRequest, Part
from core.places import find_city


@dataclass(frozen=True)
class Leg:
    """One city to plan. travelers is (name, wishes) for each person when several share the trip."""

    parsed: ParsedRequest
    travelers: list[tuple[str, list[str]]] = field(default_factory=list)


def legs(parts: list[Part]) -> tuple[list[Leg], str]:
    """The cities to plan, in visiting order. The string explains why there are none, and is empty otherwise."""
    people = {}
    for part in parts:
        people.setdefault(part.traveler, []).append(part)
    planned = []
    for index in range(max(len(theirs) for theirs in people.values())):
        # Someone who gave one request for a trip to several cities means it for all of them.
        together = [theirs[min(index, len(theirs) - 1)] for theirs in people.values()]
        if len(together) == 1:
            planned.append(Leg(ParsedRequest(**together[0].model_dump(exclude={"traveler"}))))
            continue
        merged, clash = merge_requests(together)
        if clash:
            return [], clash
        planned.append(Leg(merged, [(person.traveler, person.soft) for person in together]))
    clash = date_problem([(leg.parsed.hard.destination or f"city {number}", leg.parsed.hard) for number, leg in enumerate(planned, start=1)])
    return ([], clash) if clash else (planned, "")


def date_problem(stays: list[tuple[str, Constraints]]) -> str:
    """Why the cities' dates do not line up, or an empty string. The next city starts the day the last one ends, or the day after."""
    for (city, hard), (following, after) in zip(stays, stays[1:]):
        if not (hard.end_date and after.start_date):
            continue
        end, start = date.fromisoformat(hard.end_date), date.fromisoformat(after.start_date)
        if start < end:
            return f"The dates overlap: {city} runs until {_day(end)}, but {following} starts on {_day(start)}."
        if start > end + timedelta(days=1):
            return f"The dates leave a gap: {city} ends on {_day(end)}, but {following} starts on {_day(start)}."
    return ""


def merge_requests(people: list[Part]) -> tuple[ParsedRequest | None, str]:
    """One request everyone can live with. The string explains a clash, and is empty when they merge."""
    hards = [person.hard for person in people]
    clash = (
        _differ(people, "destination", lambda value: (find_city(value) or {"name": value})["name"])
        or _differ(people, "month", lambda value: month_name[value])
        or _dates_clash(people)
    )
    minimum = max((hard.min_temp_c for hard in hards if hard.min_temp_c is not None), default=None)
    maximum = min((hard.max_temp_c for hard in hards if hard.max_temp_c is not None), default=None)
    if not clash and minimum is not None and maximum is not None and minimum > maximum:
        clash = f"{_names(people)} want temperatures that cannot both be true."
    if clash:
        return None, clash
    dated = [hard for hard in hards if hard.start_date]
    start = max((hard.start_date for hard in dated), default=None)
    end = min((hard.end_date for hard in dated if hard.end_date), default=None)
    hard = Constraints(
        cost_level_max=min((hard.cost_level_max for hard in hards if hard.cost_level_max), default=None),
        month=None if start else _first(hards, "month"),
        min_temp_c=minimum,
        max_temp_c=maximum,
        needs_transit=any(hard.needs_transit for hard in hards) or None,
        destination=_first(hards, "destination"),
        start_date=start,
        end_date=end,
        trip_days=None if end else _first(hards, "trip_days"),
    )
    return ParsedRequest(
        hard=hard,
        soft=_union(person.soft for person in people),
        avoid=_union(person.avoid for person in people),
        assumptions=[*_union(person.assumptions for person in people), f"{_names(people)} are traveling together."],
    ), ""


def no_city_reason(leg: Leg) -> str:
    """Why no city fits, naming everything that was asked for."""
    hard = leg.parsed.hard
    if hard.destination:
        return f"{hard.destination} is not one of the cities the guides cover, so no plan was written."
    asked = [
        {1: "a cheap city", 2: "a mid-range city"}.get(hard.cost_level_max),
        "good public transit" if hard.needs_transit else None,
        f"at least {hard.min_temp_c} °C" if hard.min_temp_c is not None else None,
        f"at most {hard.max_temp_c} °C" if hard.max_temp_c is not None else None,
        f"in {month_name[hard.month]}" if hard.month else None,
    ]
    listed = ", ".join(item for item in asked if item)
    if not listed:
        return "There is nothing to plan from yet. Say which city, or what you like, your budget, or the weather you want."
    return f"No city in the guides has all of this: {listed}. No plan was written."


def _dates_clash(people: list[Part]) -> str:
    dated = [person for person in people if person.hard.start_date]
    for first in dated:
        for second in dated:
            if first.hard.start_date > (second.hard.end_date or second.hard.start_date):
                return f"{second.traveler}'s dates and {first.traveler}'s dates do not overlap."
    return "" if dated else _differ(people, "trip_days", lambda value: f"{value} days")


def _differ(people: list[Part], name: str, spell) -> str:
    """What two people want differently in one field, or an empty string."""
    asked = [(person.traveler, spell(getattr(person.hard, name))) for person in people if getattr(person.hard, name)]
    for who, value in asked[1:]:
        if value != asked[0][1]:
            hint = " To visit both, ask for one trip to the two cities." if name == "destination" else ""
            return f"{asked[0][0]} asked for {asked[0][1]} and {who} asked for {value}.{hint}"
    return ""


def _first(hards: list[Constraints], name: str):
    return next((getattr(hard, name) for hard in hards if getattr(hard, name)), None)


def _union(lists) -> list[str]:
    return list({item.casefold(): item for items in lists for item in items}.values())


def _names(people: list[Part]) -> str:
    names = [person.traveler for person in people]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _day(day: date) -> str:
    return f"{day:%b} {day.day}"
