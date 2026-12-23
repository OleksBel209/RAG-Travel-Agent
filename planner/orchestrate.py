"""Chat with the trip planner in the terminal.

Each message is read, then sent to the step it asks for: plan a new trip,
revise the current one, answer a question, save or drop a proposed revision,
or open a plan from an earlier chat. Every start is a new chat with its own
file in chats/, and the recent part of it is sent to Groq with each message.

    python -m planner.orchestrate
"""

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

from core.contract import Message, Trip
from core.places import find_city
from planner import chats
from planner.agents import budget, closing, disrupt, not_covered, verify
from planner.answer import passage_count, plan_days, write_covered, write_plan
from planner.consensus import Leg, date_problem, legs, no_city_reason
from planner.parse import parse_message, parse_request
from planner.retrieve import retrieve
from planner.tools import answer_question
from planner.travel import between

# Exchanges sent to Groq with each message, about 40 tokens each. The whole chat stays on disk.
RECENT = 10


@dataclass(frozen=True)
class Chat:
    """One conversation: its file, the current plan with one trip per city, and a revision waiting for a yes."""

    file: Path = field(default_factory=chats.new_file)
    trips: list[Trip] = field(default_factory=list)
    proposal: list[Trip] = field(default_factory=list)


def main() -> None:
    """Read messages until Ctrl+C or end of input, and print each reply."""
    chat = Chat()
    while True:
        try:
            text = " ".join(input("\nYou: ").split())
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        try:
            chat, reply = respond(text, chat)
        except Exception as error:  # keep the chat open and say what failed
            reply = f"That did not work: {error}"
        # An empty reply would leave the traveler hanging.
        print(f"\nPlanner: {reply or 'Sorry, I could not come up with a reply. Please say it another way.'}", flush=True)


def respond(text: str, chat: Chat) -> tuple[Chat, str]:
    """Send one message to the step it asks for. Returns the chat as it is now, and the reply.

    A revision is saved only on a yes. A request that cannot be planned leaves
    the current plan alone. Every exchange is added to the chat's file.
    """
    message = parse_message(text, _context(chat))
    chat, said, shown = _route(text, message, chat)
    chats.record(chat.file, text, message.kind, said, shown)
    plans = show(shown) if message.kind in ("new_trip", "change", "recall") else ""
    return chat, "\n\n".join(part for part in (plans, said) if part)


def _route(text: str, message: Message, chat: Chat) -> tuple[Chat, str, list[Trip]]:
    """Do what the message asks. Returns the chat, what the planner says, and the trips shown or saved."""
    if message.kind == "new_trip":
        trips, problem = plan(message.request or text)
        if problem:
            return chat, problem, []
        return replace(chat, trips=trips, proposal=[]), closing(trips), trips
    if message.kind == "question":
        return chat, answer_question(text, chat.proposal or chat.trips, _history(chat)), []
    if message.kind == "recall":
        file, trips, said = chats.find(text, chat.file)
        if file is None:
            return chat, "None of your earlier chats has a plan like that.", []
        return Chat(file=file, trips=trips), said, trips
    if message.kind == "approve" and chat.proposal:
        # The "Changed:" list explains the proposal. It is not part of the plan.
        kept = [trip.model_copy(update={"itinerary": trip.itinerary.split("\nChanged:")[0].rstrip()}) for trip in chat.proposal]
        return replace(chat, trips=kept, proposal=[]), message.reply, kept
    if message.kind == "reject" and chat.proposal:
        return replace(chat, proposal=[]), message.reply, []
    if message.kind == "change" and chat.trips:
        revised = revise(text, message, chat)
        if revised:
            return replace(chat, proposal=revised), closing(revised, event=text), revised
    return chat, message.reply, []


def plan(sentence: str) -> tuple[list[Trip], str]:
    """Plan every city a request names, one itinerary each. The string says why there is no plan, and is empty otherwise."""
    planned, clash = legs(parse_request(sentence).parts)
    if clash:
        return [], clash
    trips = []
    for leg in planned:
        trip, problem = _plan_city(sentence, leg, tuple(trip.destination for trip in trips))
        if problem:
            return [], problem
        trips.append(trip)
    return _connect(trips, range(len(trips))), ""


def _plan_city(sentence: str, leg: Leg, visited: tuple[str, ...]) -> tuple[Trip | None, str]:
    parsed = leg.parsed
    city, chunks = retrieve(parsed, passage_count(plan_days(parsed.hard)), visited)
    if not city:
        return None, no_city_reason(leg)
    if not chunks:
        return None, f"The guides have nothing on {city} for this, so no plan was written."
    print(f"[plan] writing {city} from {len(chunks)} passages", flush=True)
    written, missing = write_covered(
        lambda passages, left_out: write_plan(sentence, parsed, city, passages, leg.travelers, left_out),
        parsed.soft,
        city,
        chunks,
    )
    return Trip(
        sentence=sentence,
        parsed=parsed,
        destination=city,
        itinerary=written.itinerary,
        stops=written.stops,
        checks=not_covered(missing),
    ), ""


def _connect(trips: list[Trip], fresh) -> list[Trip]:
    """Link the cities: when each is left, how to get to the next, and live checks for the plans in fresh."""
    linked = []
    for index, trip in enumerate(trips):
        following = trips[index + 1].parsed.hard if index + 1 < len(trips) else None
        trip = trip.model_copy(update={"leave_date": following.start_date if following else None})
        if index in fresh:
            if index:
                trip = trip.model_copy(
                    update={"arrive": between(trips[index - 1].destination, trip.destination, trip.parsed.hard.start_date)}
                )
            trip = budget(verify(trip))
        linked.append(trip)
    return linked


def revise(text: str, message: Message, chat: Chat) -> list[Trip]:
    """The current plan with the changes worked in, for one city or several. Empty when it is not clear which city is meant.

    When the end of one city moves, the cities after it move along, so the
    dates still line up.
    """
    trips = chat.proposal or chat.trips
    versions = chats.decided(chat.file)
    earlier = versions[message.version - 1][1] if message.version and message.version <= len(versions) else []
    context = _history(chat)
    if earlier and (len(earlier) > 1 or [trip.destination for trip in earlier] != [trip.destination for trip in trips]):
        # Going back to a plan for other cities, or for several: it comes back as it was, with fresh prices and weather.
        return _connect([trip.model_copy(update={"event": text}) for trip in earlier], range(len(earlier)))
    if earlier:
        context += f"\n\nEarlier version {message.version} (the traveler is going back to it):\n{earlier[0].itinerary}"
    changes = {_which(change, trips): change for change in message.per_city()}
    if None in changes:
        return []
    revised, fresh = [*trips], set()
    for index, trip in enumerate(trips):
        shift = _end_moved(trips[index - 1], revised[index - 1]) if index else timedelta(0)
        change, event = changes.get(index), text
        if change is None:
            if not (shift and trip.parsed.hard.start_date):
                continue
            what = f"{trips[index - 1].destination} now ends on {revised[index - 1].parsed.hard.end_date}"
            change, event = Message(kind="change", change_type="dates", what=what), f"{what}, so {trip.destination} moves along"
        revised[index] = disrupt(trip.model_copy(update={"event": event, "change": _shifted(change, trip, shift), "context": context}))
        fresh.add(index)
    problem = date_problem([(trip.destination, trip.parsed.hard) for trip in revised])
    if problem:
        first = min(fresh)
        revised[first] = revised[first].model_copy(update={"checks": [*revised[first].checks, problem]})
    return _connect(revised, fresh)


def _which(change: Message, trips: list[Trip]) -> int | None:
    """Which city's plan a change is about."""
    if len(trips) == 1:
        return 0
    city = find_city(change.city)
    return next((index for index, trip in enumerate(trips) if city and trip.destination == city["name"]), None)


def _end_moved(old: Trip, new: Trip) -> timedelta:
    """How far a city's last day moved."""
    was, ends = old.parsed.hard.end_date, new.parsed.hard.end_date
    return date.fromisoformat(ends) - date.fromisoformat(was) if was and ends else timedelta(0)


def _shifted(change: Message, trip: Trip, shift: timedelta) -> Message:
    """The change, moved along with the city before it. A new first day the traveler gave is kept."""
    hard = trip.parsed.hard
    if not shift or not hard.start_date or change.new_start_date not in (None, hard.start_date):
        return change
    dates = {"new_start_date": (date.fromisoformat(hard.start_date) + shift).isoformat()}
    ends = change.new_end_date or (None if change.new_trip_days else hard.end_date)
    if ends:
        dates["new_end_date"] = (date.fromisoformat(ends) + shift).isoformat()
    return change.model_copy(update=dates)


def show(trips: list[Trip]) -> str:
    """The plans as the traveler sees them: how to get to each city, its itinerary, and the times between its stops."""
    parts = []
    for trip in trips:
        if trip.arrive:
            parts.append("\n".join(trip.arrive))
        parts.append(trip.itinerary)
        if trip.around:
            parts.append("\n".join([f"Getting around {trip.destination}, fastest first:", *trip.around]))
    return "\n\n".join(parts)


def _context(chat: Chat) -> str:
    """What parse_message needs: the trip, its decided versions, the conversation, the saved plan, any proposal."""
    if not chat.trips:
        return f"Current trip: none\nProposal waiting: no\n\n{_history(chat)}"
    current = chat.proposal or chat.trips
    versions = [f"{number}. {chats.dates(trips)}, {about}" for number, (about, trips) in enumerate(chats.decided(chat.file), start=1)]
    return (
        f"Current trip: {chats.dates(current)}\n"
        f"Asked for: {'; '.join(_asked(trip) for trip in current)}\n"
        f"Proposal waiting: {'yes' if chat.proposal else 'no'}\n\n"
        "Decided versions in this chat, oldest first (the last one is the saved plan):\n"
        + ("\n".join(versions) or "(none logged)")
        + f"\n\n{_history(chat)}\n\n"
        f"Current plan{' (the waiting proposal)' if chat.proposal else ''}:\n{_plans(current)}"
    )


def _asked(trip: Trip) -> str:
    """Such as "Chicago: cheap, art museums, not touristy"."""
    parsed = trip.parsed
    budget = {1: ["cheap"], 2: ["mid-range"]}.get(parsed.hard.cost_level_max, [])
    wishes = [*budget, *parsed.soft, *(f"not {item}" for item in parsed.avoid)]
    return f"{trip.destination}: {', '.join(wishes) or 'no preferences'}"


def _history(chat: Chat) -> str:
    """The recent conversation, plus the saved plan when a proposal is waiting."""
    said = "\n".join(_said(entry) for entry in chats.read(chat.file)[-RECENT:]) or "(nothing yet)"
    text = f"Conversation so far, oldest first:\n{said}"
    if chat.proposal:
        text += f"\n\nSaved plan (before the waiting proposal):\n{_plans(chat.trips)}"
    return text


def _plans(trips: list[Trip]) -> str:
    return "\n\n".join(trip.itinerary for trip in trips)


def _said(entry: dict) -> str:
    shown = {"new_trip": " (showed a new plan)", "change": " (showed a proposal)"}.get(entry["kind"], "") if entry.get("trips") else ""
    return f"You: {entry['you']}\nPlanner:{shown} {entry['planner']}".rstrip()


if __name__ == "__main__":
    main()
