"""Write one city's itinerary from its passages, and check that it covers everything asked for."""

from collections.abc import Callable
from datetime import date, timedelta

from pydantic import BaseModel, ConfigDict, Field

from core.contract import ParsedRequest, Plan
from core.schema import Chunk
from planner.groq import structured
from planner.retrieve import balanced

# How many times a plan that misses a wish is written again, and the extra passages each time.
REWRITES = 2
EXTRA = 4
# More passages than this could take one call past Groq's 8,000 tokens a minute.
MAX_PASSAGES = 12

SYSTEM_PROMPT = """You write a short itinerary from passages you are given. Reply with the structured object only: the itinerary, and the stops it names.

The plan is for one destination: the name given in the user message. Use that name exactly as written.
The sentence may also name other cities. They have their own plans. Do not name any other city or town.
Give every phrase in soft about the same number of stops: with "historic streets" and "good food", half the stops are historic and half are places to eat. Leave out anything listed in avoid.
Sights in one area are separate stops: name the fort, the gate, and the old station, not just the district.
Every stop you name must appear in a passage. Name the place itself, taken from the passage's text. A passage's title is often a neighborhood, which is not a place to eat or visit.
For food, name a restaurant, cafe, or market that the passage's text names.
Put stops in the same part of the city on the same day when the passages say where they are. Never say how to get from one stop to the next, how far it is, or how long it takes: not "walk to" or "nearby". Those times are looked up on a map and shown below the plan.
Do not add a flight, a hotel, or a price unless a passage states it. Do not add hours, tickets, or neighborhoods that a passage does not state.
You may mention the month from the parsed constraints. Do not state a temperature unless a passage states it.
If assumptions are listed, end with one line that starts with "Note:" and repeats them. If there are no assumptions, do not add a note.

Stops
- List every place the itinerary tells the visitor to go, in the order it visits them, spelled as in the itinerary.
- day is the number of the day the place is on. Use 1 when the itinerary has no days.
- Places to eat are stops too. Do not list the destination city or generic words such as lunch.

Days
- If the user message lists days, write every listed day, in order, and start each with its label exactly as given, such as "Day 1 (Mon Dec 15)." or "Day 1." A listed day that no passage supports says "Open day: no stop planned."
- If no days are listed, the traveler has not chosen a trip length. Do not split the plan into days. Write a list of stops instead, one line each.
- Plan 2 to 4 stops a day. If the sentence asks for more stops a day, plan that many, as far as the passages allow. You may add one short line that the day is packed, but do not cut stops for it.

Shape with days:
Destination name

Day 1 (Mon Dec 15). A sentence or two per stop, in an order a visitor can follow.
Day 2 (Tue Dec 16). More sentences.

Shape without days:
Destination name

- Stop name: one sentence a visitor can follow.
- Another stop: one sentence.

Do not add a preface or a list of tips.
"""

CHECK_PROMPT = """You check how a trip plan covers what the traveler asked for. Reply with the structured object only.

stops: one entry for every numbered stop, none left out. wishes is the numbers of the wishes that stop is for, or an empty list.
- Read a wish the way a traveler means it: old buildings, monuments, and old quarters are all for "historic streets".
- A restaurant near a museum is not for "art museums". Only a place to eat or a food market is for a food wish.

met: the numbers of the wishes the plan meets without a stop of their own.
- A wish about mood, pace, or company, such as "relaxed", when the plan suits it.
- An instruction, such as "drop the museum" or "start later", when the plan follows it.
- Any wish about a hotel. Hotels are looked up elsewhere.
- Never a wish for a kind of place.
"""


class StopFit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stop: int
    wishes: list[int] = Field(default_factory=list)


class Fit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stops: list[StopFit] = Field(default_factory=list)
    met: list[int] = Field(default_factory=list)


def write_covered(write: Callable[[list[Chunk], list[str]], Plan], wishes: list[str], city: str, chunks: list[Chunk]) -> tuple[Plan, list[str]]:
    """Write a plan, check it against the wishes, and write it again until each has its share.

    write takes the passages and the wishes the last try gave too little. Each
    new try gets extra passages for those. Returns the plan and the wishes it
    still does not cover after REWRITES more tries, so the traveler can be told.
    """
    plan = write(chunks, [])
    for attempt in range(1, REWRITES + 1):
        short, _missing = coverage(wishes, plan)
        if not short:
            return plan, []
        print(f"[check] too little for {', '.join(short)}, writing again ({attempt} of {REWRITES})", flush=True)
        chunks = [*balanced(short, city, EXTRA, {chunk.id for chunk in chunks}), *chunks][:MAX_PASSAGES]
        plan = write(chunks, short)
    return plan, coverage(wishes, plan)[1]


def coverage(wishes: list[str], plan: Plan) -> tuple[list[str], list[str]]:
    """The wishes with too few stops, and the ones with nothing at all. Groq sorts the stops, the code counts them."""
    if not wishes:
        return [], []
    fit = structured(
        CHECK_PROMPT,
        f"Wishes:\n{_numbered(wishes)}\n\nStops:\n{_numbered([stop.name for stop in plan.stops])}\n\nPlan:\n{plan.itinerary}",
        Fit,
    )
    counts = [sum(number in stop.wishes for stop in fit.stops) for number in range(1, len(wishes) + 1)]
    missing = [wish for number, wish in enumerate(wishes, start=1) if not counts[number - 1] and number not in fit.met]
    few = [wish for wish, count in zip(wishes, counts) if count and count * 2 < max(counts)]
    return [*missing, *few], missing


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{number}. {item}" for number, item in enumerate(items, start=1)) or "(none)"


def write_plan(
    sentence: str,
    parsed: ParsedRequest,
    destination: str,
    chunks: list[Chunk],
    travelers: list[tuple[str, list[str]]] = (),
    missing: list[str] = (),
) -> Plan:
    """Write one city's plan and list its stops in the same call.

    travelers are (name, soft phrases) when several people share the trip. The
    plan then ends with a Compromise line. missing are the wishes the last
    try left out.
    """
    prompt = SYSTEM_PROMPT
    if travelers:
        prompt += (
            "\nSeveral people are traveling together. Give each person at least one stop from the passages. "
            'End the itinerary with one line that starts with "Compromise:" and says what was shared or dropped. '
            "That line is last, after a Note line if there is one."
        )
    plan = structured(prompt, _user_message(sentence, parsed, destination, chunks, travelers, missing), Plan)
    if plan.itinerary.lstrip().startswith(destination):
        return plan
    return plan.model_copy(update={"itinerary": f"{destination}\n\n{plan.itinerary.lstrip()}"})


def day_labels(start_date: str, end_date: str) -> list[str]:
    """One label per trip day, from start_date to end_date: "Day 1 (Mon Dec 15)", ..."""
    day = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    labels = []
    while day <= end:
        labels.append(f"Day {len(labels) + 1} ({day:%a %b} {day.day})")
        day += timedelta(days=1)
    return labels


def plan_days(hard) -> list[str]:
    """The day labels a plan uses: dated with both dates, numbered with only a length, none without either."""
    if hard.start_date and hard.end_date:
        return day_labels(hard.start_date, hard.end_date)
    if hard.trip_days:
        return [f"Day {number}" for number in range(1, hard.trip_days + 1)]
    return []


def passage_count(days: list[str]) -> int:
    """How many passages to fetch: one per day, at least 8, at most 12.

    The cap keeps one writer call under Groq's free-tier limit of 8,000 tokens a minute.
    """
    return min(MAX_PASSAGES, max(8, len(days)))


def passages_text(chunks: list[Chunk]) -> str:
    """The passages as the prompts show them, numbered."""
    return "\n\n".join(
        f"[{index}] {chunk.destination} — {chunk.name} — {chunk.section} / {chunk.topic}\n{chunk.text.strip()}"
        for index, chunk in enumerate(chunks, start=1)
    )


def _user_message(sentence, parsed, destination, chunks, travelers, missing) -> str:
    assumptions = "\n".join(f"- {item}" for item in parsed.assumptions) or "(none)"
    days = "\n".join(plan_days(parsed.hard)) or "(none: no dates or trip length given)"
    message = (
        f"Sentence: {sentence}\n\n"
        f"Parsed request:\n{parsed.model_dump_json(exclude_none=True)}\n\n"
        f"Assumptions:\n{assumptions}\n\n"
        f"Destination: {destination}\n\n"
        f"Days:\n{days}\n\n"
        f"Passages:\n{passages_text(chunks)}"
    )
    if travelers:
        lines = "\n".join(f"- {name}: {', '.join(phrases) or '(no extra preferences)'}" for name, phrases in travelers)
        message += f"\n\nTravelers:\n{lines}"
    if missing:
        message += f"\n\nThe last try had too few stops for these. Give them as many as the others: {', '.join(missing)}"
    return message
