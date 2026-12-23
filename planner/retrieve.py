"""Pick the city for one request and gather its passages, with an equal share for every wish."""

from itertools import zip_longest

from core.contract import ParsedRequest
from core.destinations import destination_filter, filter_destinations, search
from core.places import find_city
from core.schema import Chunk

# How deep each wish is searched when several cities pass and one has to be picked.
DEPTH = 20


def retrieve(parsed: ParsedRequest, k: int = 8, skip: tuple[str, ...] = ()) -> tuple[str, list[Chunk]]:
    """The city that fits best and up to k of its passages. The city is empty when none fits.

    A city the traveler names is used as asked: "a cheap trip to New York" means
    cheap things in New York, not no trip. Without a name, every hard constraint
    has to pass. skip lists cities the trip already visits.
    """
    wishes = parsed.soft
    if parsed.hard.destination:
        named = find_city(parsed.hard.destination)
        if named is None:
            return "", []
        if parsed.hard.cost_level_max == 1:
            wishes = [f"budget {wish}" for wish in wishes] or ["budget things to do"]
        return named["name"], balanced(wishes, named["name"], k)
    if not wishes and destination_filter(parsed.hard) is None:
        return "", []  # nothing asked for yet
    names = [name for name in filter_destinations(parsed.hard) if name not in skip]
    if not names:
        return "", []
    city = _best_city(wishes, names)
    return city, balanced(wishes, city, k)


def balanced(wishes: list[str], city: str, k: int, skip: set[str] = frozenset()) -> list[Chunk]:
    """Up to k passages about one city. Each wish is searched on its own and they take turns, best first.

    One search for "art museums good food" comes back almost all restaurants,
    because eating guides match it so well. Taking turns keeps every wish in.
    """
    lists = [search(wish, [city], k + len(skip)) for wish in wishes or [""]]
    picked = {}
    for turn in zip_longest(*lists):
        for chunk in turn:
            if chunk is not None and chunk.id not in skip:
                picked.setdefault(chunk.id, chunk)
    return list(picked.values())[:k]


def _best_city(wishes: list[str], names: list[str]) -> str:
    """The city that does best across all the wishes, not only the strongest one."""
    if len(names) == 1:
        return names[0]
    scores = dict.fromkeys(names, 0.0)
    for wish in wishes or [""]:
        ranks = {}
        for rank, chunk in enumerate(search(wish, names, DEPTH), start=1):
            ranks.setdefault(chunk.destination, rank)
        for name, rank in ranks.items():
            scores[name] = scores.get(name, 0.0) + 1 / rank
    best = max(scores, key=scores.get)
    print(f"[retrieve] {best} fits best of {len(names)} cities", flush=True)
    return best

