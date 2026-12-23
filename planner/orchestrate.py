"""Chat with the trip planner in the terminal, as a LangGraph graph.

Every message goes through the graph once. read works out what the message is,
and the graph sends it to the step it asks for. A new plan and a changed plan
share the same live checks and closing paragraph. While a changed plan waits
for a yes, the graph is paused in wait. LangGraph remembers the chat between
messages, and record writes it to its own file in chats/.

    python -m planner.orchestrate
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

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


@dataclass
class Chat:
    """The graph's state: one conversation. LangGraph keeps it between messages."""

    file: Path
    text: str = ""
    # The current plan, one trip per city, and a revision waiting for a yes.
    trips: list[Trip] = field(default_factory=list)
    proposal: list[Trip] = field(default_factory=list)
    # The rest is about the message being answered. read clears it.
    message: Message | None = None
    draft: list[Trip] = field(default_factory=list)
    fresh: list[int] = field(default_factory=list)
    shown: list[Trip] = field(default_factory=list)
    said: str = ""


def main() -> None:
    """Read messages until Ctrl+C or end of input, and print each reply."""
    while True:
        try:
            text = " ".join(input("\nYou: ").split())
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        try:
            reply = respond(text)
        except Exception as error:  # keep the chat open and say what failed
            reply = f"That did not work: {error}"
        # An empty reply would leave the traveler hanging.
        print(f"\nPlanner: {reply or 'Sorry, I could not come up with a reply. Please say it another way.'}", flush=True)


def respond(text: str, thread: str = "chat") -> str:
    """Run one message through the graph and return the reply. thread names the conversation LangGraph continues."""
    config = {"configurable": {"thread_id": thread}}
    before = GRAPH.get_state(config)
    if before.interrupts:
        step = Command(resume=text)
    else:
        step = {"text": text} if before.values else {"text": text, "file": chats.new_file()}
    after = GRAPH.invoke(step, config)
    plans = show(after["shown"]) if after["message"].kind in ("new_trip", "change", "recall") else ""
    return "\n\n".join(part for part in (plans, after["said"]) if part)


def read(chat: Chat) -> dict:
    """Read the message: what kind it is and, for a change, what changed. Its reply stands unless a later step has a better one."""
    message = parse_message(chat.text, _context(chat))
    return {"message": message, "said": message.reply, "draft": [], "fresh": [], "shown": []}


def next_step(chat: Chat) -> str:
    """Where the message goes. A yes needs a proposal and a change needs a plan. Otherwise read's reply is the answer."""
    kind = chat.message.kind
    if kind in ("approve", "reject"):
        return kind if chat.proposal else "record"
    if kind == "change":
        return "revise" if chat.trips else "record"
    return kind if kind in ("new_trip", "question", "recall") else "record"


def new_trip(chat: Chat) -> dict:
    drafts, problem = plan(chat.message.request or chat.text)
    return {"draft": drafts, "fresh": [*range(len(drafts))], "said": problem}


def change(chat: Chat) -> dict:
    drafts, fresh = revise(chat)
    return {"draft": drafts, "fresh": fresh}


def has_draft(chat: Chat) -> str:
    return "check" if chat.draft else "record"


def check(chat: Chat) -> dict:
    return {"draft": connect(chat.draft, chat.fresh)}


def close(chat: Chat) -> dict:
    """Write the closing paragraph. A new plan replaces the current one. A changed plan waits for a yes."""
    if chat.message.kind == "change":
        return {"said": closing(chat.draft, event=chat.text), "shown": chat.draft, "proposal": chat.draft}
    return {"said": closing(chat.draft), "shown": chat.draft, "trips": chat.draft, "proposal": []}


def question(chat: Chat) -> dict:
    return {"said": answer_question(chat.text, chat.proposal or chat.trips, _history(chat))}


def recall(chat: Chat) -> dict:
    """Open a plan from an earlier chat, and carry on in that chat's file."""
    file, trips, said = chats.find(chat.text, chat.file)
    if file is None:
        return {"said": "None of your earlier chats has a plan like that."}
    return {"file": file, "trips": trips, "proposal": [], "shown": trips, "said": said}


def approve(chat: Chat) -> dict:
    """Save the proposal. The "Changed:" list explains it and is not part of the plan."""
    kept = [trip.model_copy(update={"itinerary": trip.itinerary.split("\nChanged:")[0].rstrip()}) for trip in chat.proposal]
    return {"trips": kept, "proposal": [], "shown": kept}


def reject(chat: Chat) -> dict:
    return {"proposal": []}


def record(chat: Chat) -> dict:
    """Add the exchange to the chat's file."""
    chats.record(chat.file, chat.text, chat.message.kind, chat.said, chat.shown)
    return {}


def is_waiting(chat: Chat) -> str:
    return "wait" if chat.proposal else END


def wait(chat: Chat) -> dict:
    """Pause until the traveler answers the proposal. Any message will do: a yes, a no, or another change."""
    return {"text": interrupt("Keep the changed plan?")}


def build():
    """The chat as a graph, with its state kept in memory."""
    graph = StateGraph(Chat)
    for name, step in (("read", read), ("new_trip", new_trip), ("revise", change), ("check", check), ("close", close),
                       ("question", question), ("recall", recall), ("approve", approve), ("reject", reject),
                       ("record", record), ("wait", wait)):
        graph.add_node(name, step)
    graph.add_edge(START, "read")
    graph.add_conditional_edges("read", next_step, ["new_trip", "revise", "question", "recall", "approve", "reject", "record"])
    for name in ("new_trip", "revise"):
        graph.add_conditional_edges(name, has_draft, ["check", "record"])
    graph.add_edge("check", "close")
    for name in ("close", "question", "recall", "approve", "reject"):
        graph.add_edge(name, "record")
    graph.add_conditional_edges("record", is_waiting, ["wait", END])
    graph.add_edge("wait", "read")
    types = [(kind.__module__, kind.__name__) for kind in (Trip, Message)]
    return graph.compile(checkpointer=InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=types)))


def plan(sentence: str) -> tuple[list[Trip], str]:
    """Write a plan for every city a request names, not checked yet. The string says why there is none, and is empty otherwise."""
    planned, clash = legs(parse_request(sentence).parts)
    if clash:
        return [], clash
    trips = []
    for leg in planned:
        trip, problem = _plan_city(sentence, leg, tuple(trip.destination for trip in trips))
        if problem:
            return [], problem
        trips.append(trip)
    return trips, ""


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


def connect(trips: list[Trip], fresh: list[int]) -> list[Trip]:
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


def revise(chat: Chat) -> tuple[list[Trip], list[int]]:
    """The current plan with the message's changes worked in, and which cities changed. Empty when it is not clear which city is meant.

    When the end of one city moves, the cities after it move along, so the
    dates still line up.
    """
    text, message, trips = chat.text, chat.message, chat.proposal or chat.trips
    versions = chats.decided(chat.file)
    earlier = versions[message.version - 1][1] if message.version and message.version <= len(versions) else []
    context = _history(chat)
    if earlier and (len(earlier) > 1 or [trip.destination for trip in earlier] != [trip.destination for trip in trips]):
        # Going back to a plan for other cities, or for several: it comes back as it was, with fresh prices and weather.
        return [trip.model_copy(update={"event": text}) for trip in earlier], [*range(len(earlier))]
    if earlier:
        context += f"\n\nEarlier version {message.version} (the traveler is going back to it):\n{earlier[0].itinerary}"
    changes = {_which(change, trips): change for change in message.per_city()}
    if None in changes:
        return [], []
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
    return revised, sorted(fresh)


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


GRAPH = build()

if __name__ == "__main__":
    main()
