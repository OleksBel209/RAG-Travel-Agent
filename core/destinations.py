"""
How this file fits into the system:
    1. planner/parse.py turns the user's sentence into hard constraints (budget, month,
       temperature, transit, a named city) and soft preferences ("historic").
    2. filter_destinations() keeps only the cities that meet every hard constraint.
    3. search() finds the guide passages that best match the soft preferences,
       optionally only inside the cities that passed step 2.
    4. planner/answer.py writes the itinerary from those passages.
    5. planner/retrieve.py calls steps 2 and 3.

Where the data lives (one Pinecone index, two namespaces):
    - "guides" (core/store.py NAMESPACE): the text passages ingest.py loads.
      Each passage says which destination it belongs to in its "destination" field.
    - "destinations": one record of facts per destination, used by the filter.
      ingest.py writes these records (see add_destination_records). Each record
      has the city's names, cost_level, has_transit, temp_1..temp_12, and rain_1..rain_12.
      The fields each record can have are listed above destination_filter().
"""

import time

import requests
from dotenv import load_dotenv

from core.contract import Constraints
from core.schema import Chunk
from core.store import NAMESPACE, connect

DESTINATION_NAMESPACE = "destinations"
MONTHS = range(1, 13)
TEMPERATURE_URL = "https://archive-api.open-meteo.com/v1/archive"
TEMPERATURE_START = "2015-01-01"
TEMPERATURE_END = "2024-12-31"
# Open-Meteo's per-minute limit: wait this long, this many times, before giving up.
LIMIT_WAIT_SECONDS = 61
LIMIT_TRIES = 5

# The most cities one filter call can return
MAX_DESTINATIONS = 1000
FILTER_ONLY_QUERY = "destination"

# Used by search() when the user gave no soft preferences, for example
# "cheap, warm in March". Without it, an empty query would have nothing to match.
DEFAULT_QUERY = "overview of the city and things to do"


def filter_destinations(constraints) -> list[str]:
    """Return the names of cities that meet every hard constraint that is set.

    constraints is a Constraints object from core/contract.py (a plain dict with the
    same fields also works). Fields left as None are ignored.

    The work happens inside Pinecone: the constraints are turned into a
    Pinecone filter, and Pinecone returns only the city records that match.

    Two rules worth knowing:
    - Unknown data never passes. If a city's record has no cost_level and the
      user set a budget, that city is left out rather than guessed.
    - Temperature limits apply to the requested month. With no month
      ("somewhere warm"), a city passes if any month of the year fits.
    """
    if not isinstance(constraints, Constraints):
        constraints = Constraints.model_validate(constraints)
    kwargs = {
        "namespace": DESTINATION_NAMESPACE,
        "top_k": MAX_DESTINATIONS,
        "inputs": {"text": FILTER_ONLY_QUERY},
        "fields": ["destination"],  
    }
    filt = destination_filter(constraints)
    if filt:
        kwargs["filter"] = filt
    load_dotenv()
    hits = connect().search(**kwargs).result.hits
    names = [hit.fields["destination"] for hit in hits if hit.fields.get("destination")]
    print(f"[destinations] {len(names)} pass: {', '.join(names) or 'none'}", flush=True)
    return names


# Fields a city record in the "destinations" namespace can have. Any field may
# be missing. A missing field just fails a constraint that needs it.
#
#   _id           "destination:Chicago"
#   chunk_text    "Chicago, Illinois"     required: Pinecone turns this into the vector
#   destination   "Chicago"               spelled exactly like the "destination" of the guide passages
#   names         ["chicago", "chi-town"] lowercase name plus nicknames, so "NYC" can match
#   cost_level    2                       1 cheap, 2 mid-range, 3 expensive
#   has_transit   true                    good public transit or not
#   temp_1..temp_12  4.4                  average temperature per month, in °C
#   rain_1..rain_12  2.1                  average rain per day in that month, in mm
def destination_filter(constraints) -> dict | None:
    """Translate hard constraints into a Pinecone filter, or None if none are set.

    Example: cheap + warm in March becomes
        {"$and": [{"cost_level": {"$lte": 1}}, {"temp_3": {"$gte": 18}}]}
    which Pinecone reads as "cost_level at most 1 AND March average at least 18 °C".
    """
    parts = []
    if constraints.destination:
        # names holds lowercase spellings, so compare in lowercase too.
        parts.append({"names": {"$in": [constraints.destination.strip().casefold()]}})
    if constraints.cost_level_max is not None:
        parts.append({"cost_level": {"$lte": constraints.cost_level_max}})
    if constraints.needs_transit:
        parts.append({"has_transit": {"$eq": True}})
    temperature = temperature_filter(constraints)
    if temperature:
        parts.append(temperature)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def temperature_filter(constraints) -> dict | None:
    """The temperature part of the filter: a minimum, a maximum, or both."""
    bounds = {}
    if constraints.min_temp_c is not None:
        bounds["$gte"] = constraints.min_temp_c
    if constraints.max_temp_c is not None:
        bounds["$lte"] = constraints.max_temp_c
    if not bounds:
        return None
    if constraints.month:
        return {f"temp_{constraints.month}": bounds}
    # No month given: the city passes if January OR February OR ... fits.
    return {"$or": [{f"temp_{month}": bounds} for month in MONTHS]}


def search(query, allowed_destinations=None, k=8, **filters) -> list[Chunk]:
    """Return the k guide passages that best match query, best first.

    query is the text to match by meaning, such as "historic, not touristy".

    allowed_destinations controls which cities are searched:
    - None (the default) searches every city.
    - A list searches only those cities.
    - An empty list returns nothing. retrieve.py passes the filter's result
      here, and an empty result means no city met the hard constraints, so
      searching everywhere would recommend cities that break them.

    filters narrows the search by any other field of the passages, for example:
        topic="food"
        price_band=["budget", "mid-range"]          (a list means "any of these")
        entity_type={"$in": ["city", "district"]}   (a raw Pinecone operator)

    Destination summary cards are left out unless entity_type is given, the
    same default store.search uses, since they repeat text from other passages.
    """
    if allowed_destinations is not None:
        allowed = [str(name).strip() for name in allowed_destinations if str(name).strip()]
        if not allowed:
            return []
        filters["destination"] = allowed
    if int(k) <= 0:
        return []
    filters.setdefault("entity_type", {"$nin": ["destination_card"]})
    load_dotenv()
    response = connect().search(
        namespace=NAMESPACE,
        top_k=int(k),
        inputs={"text": (query or "").strip() or DEFAULT_QUERY},
        filter=pinecone_filter(filters),
    )
    return [to_chunk(hit) for hit in response.result.hits]


def pinecone_filter(filters) -> dict:
    """Turn simple keyword filters into Pinecone's filter format.

    A list becomes "any of these" ($in), a dict is passed through unchanged as
    a Pinecone operator, and a single value becomes "equal to" ($eq).
    """
    result = {}
    for field, value in filters.items():
        if isinstance(value, dict):
            result[field] = value
        elif isinstance(value, (list, tuple, set)):
            result[field] = {"$in": list(value)}
        else:
            result[field] = {"$eq": value}
    return result


def add_destination_records(places) -> None:
    """Write one destination record per place, including cost, transit, temperature, and rain.

    ingest.py calls this after loading the guide passages. places are the
    place dicts it already has. An existing record is updated, not skipped,
    so a later run can fill in facts that were missing.

    cost_level and has_transit come from the city list. temp_1..temp_12 are
    the mean of Open-Meteo's daily average temperature for each month across
    2015–2024, at the place's coordinates, and rain_1..rain_12 the mean daily
    rain in mm. They are reference values, not a live forecast.
    """
    from core.places import COUNTRY

    load_dotenv()
    index = connect()
    records = [destination_record(place, COUNTRY) for place in places]
    # Pinecone accepts at most 96 records per upload when it embeds the text.
    for start in range(0, len(records), 96):
        index.upsert_records(records=records[start : start + 96], namespace=DESTINATION_NAMESPACE)
    print(f"[destinations] updated {len(records)} records", flush=True)
    for record in records:
        temps = ", ".join(f"{month}={record[f'temp_{month}']}" for month in MONTHS)
        print(
            f"[destinations] {record['destination']}: cost {record['cost_level']}, "
            f"transit {record['has_transit']}, {temps}",
            flush=True,
        )


def destination_record(place, country) -> dict:
    """One Pinecone destination record, including the facts the filter reads."""
    name = place["name"]
    for field in ("cost_level", "has_transit", "lat", "lon", "region"):
        if place.get(field) is None:
            raise RuntimeError(f"{name} is missing {field}")
    cost = int(place["cost_level"])
    if cost not in (1, 2, 3):
        raise RuntimeError(f"{name} has cost_level {cost}, expected 1, 2, or 3")
    names = []
    for alias in [name, *place.get("aliases", [])]:
        key = str(alias).strip().casefold()
        if key and key not in names:
            names.append(key)
    record = {
        "_id": f"destination:{name}",
        "chunk_text": f"{name}, {place['region']}, {place.get('country') or country}",
        "destination": name,
        "names": names,
        "cost_level": cost,
        "has_transit": bool(place["has_transit"]),
    }
    record.update(monthly_climate(float(place["lat"]), float(place["lon"])))
    return record


def monthly_climate(lat, lon) -> dict:
    """Monthly averages at a coordinate across 2015–2024.

    temp_1..temp_12 are the mean daily temperature in °C. rain_1..rain_12 are
    the mean daily rain in mm, so 25 in July means a wet month.
    """
    # Ten years of daily data counts as many requests, so Open-Meteo's per-minute limit is hit after a few cities.
    for _attempt in range(LIMIT_TRIES):
        response = _archive(lat, lon)
        if response.status_code != 429:
            break
        print(f"[destinations] Open-Meteo limit reached, waiting {LIMIT_WAIT_SECONDS} s", flush=True)
        time.sleep(LIMIT_WAIT_SECONDS)
    response.raise_for_status()
    daily = response.json().get("daily") or {}
    days = daily.get("time") or []
    temps = daily.get("temperature_2m_mean") or []
    rain = daily.get("precipitation_sum") or []
    if not days or len(days) != len(temps) or len(days) != len(rain):
        raise RuntimeError(f"Open-Meteo returned no daily weather for {lat}, {lon}")
    averages = {}
    for field, readings in (("temp", temps), ("rain", rain)):
        buckets = {month: [] for month in MONTHS}
        for day, reading in zip(days, readings):
            if reading is not None:
                buckets[int(day[5:7])].append(float(reading))
        for month, values in buckets.items():
            if not values:
                raise RuntimeError(f"Open-Meteo returned no {field} readings for month {month}")
            averages[f"{field}_{month}"] = round(sum(values) / len(values), 1)
    return averages


def _archive(lat, lon):
    return requests.get(
        TEMPERATURE_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": TEMPERATURE_START,
            "end_date": TEMPERATURE_END,
            "daily": "temperature_2m_mean,precipitation_sum",
            "timezone": "auto",
        },
        timeout=60,
        headers={"User-Agent": "cs4701-travel/0.1 (Cornell CS 4701 student project; educational)"},
    )


def main() -> None:
    """Fill cost, transit, and monthly temperatures for the cities already listed.

    This does not download guides. A full ingest calls the same update after
    the passages are loaded, using coordinates from each city's guide when
    the guide has them.
    """
    from core.places import CITIES

    add_destination_records(CITIES)


if __name__ == "__main__":
    main()


def to_chunk(hit) -> Chunk:
    """Turn one Pinecone result into the Chunk object answer.py expects.

    Pinecone stores the passage text as "chunk_text" and the id separately,
    while Chunk calls them "text" and "id".
    """
    fields = dict(hit.fields)
    fields["text"] = fields.pop("chunk_text", "")
    return Chunk.model_validate({**fields, "id": hit.id})
