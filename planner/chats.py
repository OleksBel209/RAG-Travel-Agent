"""Chat history: one local file per chat in chats/, which git ignores.

Each line of a file is one exchange: what the traveler said, how it was read,
what the planner said, and the whole plan shown or saved, one trip per city.
"""

import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from core.contract import Trip
from planner.groq import structured

FOLDER = Path("chats")
# Plans Groq reads at a time when it looks for an old one, about 200 tokens each.
BATCH = 10
SNIPPET_CHARS = 600

FIND_PROMPT = """You find the earlier trip plan a traveler is asking for. Reply with the structured object only.

plan: the number of the plan that matches what they describe, such as its city, its dates, or what is in it. If several match, the first one listed, which is the newest. Null when none matches. Do not settle for a plan in another city than the one they name.
reply: one short, friendly sentence that says which trip this is, by its cities and dates, and when it was last used. Never mention its number in the list. Empty when none matches.
"""


class Found(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: int | None = None
    reply: str = ""


def new_file() -> Path:
    """Where a new chat goes. The file appears with the first message."""
    return FOLDER / f"{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"


def record(file: Path, text: str, kind: str, said: str, trips: list[Trip] | None) -> None:
    """Add one exchange to a chat."""
    entry = {"you": text, "kind": kind, "planner": said}
    if trips:
        entry["trips"] = [trip.model_dump(mode="json", exclude={"context", "checks"}) for trip in trips]
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8") as chat:
        chat.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read(file: Path) -> list[dict]:
    """Every exchange of a chat, oldest first."""
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]


def decided(file: Path) -> list[tuple[str, list[Trip]]]:
    """The plans a chat settled on, oldest first: every new plan and every change the traveler approved."""
    plans = []
    for entry in read(file):
        if entry["kind"] in ("new_trip", "approve") and entry.get("trips"):
            trips = [Trip.model_validate(trip) for trip in entry["trips"]]
            event = next((trip.event for trip in trips if trip.event), "")
            plans.append((f'after "{event}"' if event else f'from "{trips[0].sentence}"', trips))
    return plans


def find(text: str, current: Path) -> tuple[Path | None, list[Trip], str]:
    """The earlier chat and plan the traveler asks for, and what to say about it. No file when nothing matches.

    The latest plan of every chat comes first, newest chat first, because that
    is the itinerary the traveler ended up with. Older versions come after.
    """
    files = sorted((file for file in FOLDER.glob("*.jsonl") if file != current), key=lambda file: file.stat().st_mtime, reverse=True)
    plans = [(file, list(reversed(decided(file)))) for file in files]
    latest = [(file, versions[0]) for file, versions in plans if versions]
    older = [(file, version) for file, versions in plans for version in versions[1:]]
    for candidates in (latest, older):
        for start in range(0, len(candidates), BATCH):
            batch = candidates[start : start + BATCH]
            listed = "\n\n".join(f"Plan {number}, {_about(file, version)}" for number, (file, version) in enumerate(batch, start=1))
            answer = structured(FIND_PROMPT, f"They ask: {text}\n\n{listed}", Found)
            if answer.plan and answer.plan <= len(batch):
                file, (_about_it, trips) = batch[answer.plan - 1]
                print(f"[chats] opening {file.name}", flush=True)
                return file, trips, answer.reply
    return None, [], ""


def _about(file: Path, version: tuple[str, list[Trip]]) -> str:
    about, trips = version
    made = datetime.fromtimestamp(file.stat().st_mtime)
    # Every city gets its share, so a long first city cannot push the others out.
    share = SNIPPET_CHARS // len(trips)
    plans = "\n".join(trip.itinerary[:share] for trip in trips)
    return f"last used {made:%b} {made.day}, {made.year}, {dates(trips)}, {about}:\n{plans}"


def dates(trips: list[Trip]) -> str:
    """Such as "Chicago 2026-12-20 to 2026-12-23, then New York City 2026-12-24 to 2026-12-26"."""
    parts = []
    for trip in trips:
        hard = trip.parsed.hard
        if hard.start_date:
            when = f"{hard.start_date} to {hard.end_date or 'an open end'}"
        else:
            when = f"{hard.trip_days} days, no dates" if hard.trip_days else "no dates or trip length"
        parts.append(f"{trip.destination} {when}")
    return ", then ".join(parts)
