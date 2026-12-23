"""Live lookups for the agents: weather, places, travel times, ways between cities, and hotel prices."""

import os
from datetime import date, timedelta

import requests
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from core.places import find_city

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
SUGGEST_URL = "https://places.googleapis.com/v1/places:autocomplete"
DETAILS_URL = "https://places.googleapis.com/v1/places/{id}"
ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
WEB_URL = "https://api.tavily.com/search"
RATES_URL = "https://api.liteapi.travel/v3.0/hotels/rates"
AGENT = {"User-Agent": "cs4701-travel/0.1 (Cornell CS 4701 student project; educational)"}
# Ways to get between two stops. DRIVE also stands in for a taxi or rideshare.
MODES = ("DRIVE", "TRANSIT", "BICYCLE", "WALK")
# Google looks for places around the city, up to this far out. It is the largest circle it accepts.
NEARBY_METERS = 50000.0
# Google has transit timetables for up to 100 days ahead.
TIMETABLE_DAYS = 100
# Past years to look at when a trip is too far ahead for a forecast.
PAST_YEARS = 5


class DailyForecast(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str
    weather_code: int
    high_c: float
    low_c: float
    precipitation_probability: int | None = None


class PastDay(BaseModel):
    """The weather one day had in an earlier year."""

    model_config = ConfigDict(extra="forbid")

    date: str
    high_c: float
    low_c: float
    rain_mm: float


class Suggestion(BaseModel):
    """One option from Google's search bar."""

    model_config = ConfigDict(extra="forbid")

    id: str
    text: str


class RouteTime(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str
    minutes: int
    fare: str = ""


class HotelStay(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    nightly: float
    currency: str


def forecast(lat, lon, start_date, end_date) -> list[DailyForecast]:
    """Daily forecast at a coordinate. Dates are YYYY-MM-DD."""
    start, end = _dates(start_date, end_date)
    response = requests.get(
        FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
        },
        headers=AGENT,
        timeout=30,
    )
    _raise_for_status(response, "Open-Meteo")
    daily = response.json().get("daily") or {}
    days = daily.get("time") or []
    codes = daily.get("weather_code") or []
    highs = daily.get("temperature_2m_max") or []
    lows = daily.get("temperature_2m_min") or []
    chances = list(daily.get("precipitation_probability_max") or [])
    chances.extend([None] * (len(days) - len(chances)))
    rows = []
    for day, code, high, low, chance in zip(days, codes, highs, lows, chances):
        if None in (code, high, low):
            continue
        rows.append(
            DailyForecast(
                date=day,
                weather_code=int(code),
                high_c=round(float(high), 1),
                low_c=round(float(low), 1),
                precipitation_probability=None if chance is None else int(chance),
            )
        )
    if not rows:
        raise RuntimeError(f"Open-Meteo returned no forecast for {lat}, {lon}")
    return rows


def past_weather(lat, lon, first: date, last: date) -> list[PastDay]:
    """The same days in the last PAST_YEARS years, for dates no forecast covers yet."""
    found = []
    back = 0
    years = 0
    while years < PAST_YEARS:
        back += 1
        start, end = _years_back(first, back), _years_back(last, back)
        if end > date.today() - timedelta(days=7):
            continue  # the archive is a few days behind
        years += 1
        response = requests.get(
            ARCHIVE_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
            },
            headers=AGENT,
            timeout=30,
        )
        _raise_for_status(response, "Open-Meteo")
        daily = response.json().get("daily") or {}
        rows = zip(*(daily.get(name) or [] for name in ("time", "temperature_2m_max", "temperature_2m_min", "precipitation_sum")))
        found.extend(PastDay(date=day, high_c=high, low_c=low, rain_mm=rain) for day, high, low, rain in rows if None not in (high, low, rain))
    if not found:
        raise RuntimeError(f"Open-Meteo has no past weather for {lat}, {lon}")
    return found


def _years_back(day: date, years: int) -> date:
    # Feb 29 becomes Feb 28 in a year without one.
    return day.replace(year=day.year - years, day=28 if (day.month, day.day) == (2, 29) else day.day)


def suggestions(name: str, city: str) -> list[Suggestion]:
    """What Google's search bar offers near the city while someone types name.

    When nothing comes up, the last word is dropped and it tries again, the way
    a person shortens a search. Needs GOOGLE_PLACES_API_KEY.
    """
    home = _home(city)
    words = str(name or "").split()
    while words:
        response = requests.post(
            SUGGEST_URL,
            headers={"X-Goog-Api-Key": _key("GOOGLE_PLACES_API_KEY"), "Content-Type": "application/json"},
            json={
                "input": " ".join(words),
                "locationBias": {
                    "circle": {"center": {"latitude": home["lat"], "longitude": home["lon"]}, "radius": NEARBY_METERS}
                },
            },
            timeout=30,
        )
        _raise_for_status(response, "Google Places")
        offered = [item["placePrediction"] for item in response.json().get("suggestions") or [] if "placePrediction" in item]
        if offered:
            return [Suggestion(id=place["placeId"], text=place["text"]["text"]) for place in offered]
        words = words[:-1]
    return []


def weekly_hours(place_id: str) -> list[str]:
    """Google's schedule for a place, one line per weekday, such as "Monday: Closed". Empty when it lists none."""
    response = requests.get(
        DETAILS_URL.format(id=place_id),
        headers={"X-Goog-Api-Key": _key("GOOGLE_PLACES_API_KEY"), "X-Goog-FieldMask": "regularOpeningHours.weekdayDescriptions"},
        timeout=30,
    )
    _raise_for_status(response, "Google Places")
    lines = (response.json().get("regularOpeningHours") or {}).get("weekdayDescriptions") or []
    # Google spaces times with narrow no-break spaces. Plain spaces read better.
    return [" ".join(str(line).split()) for line in lines]


def routes(origin: dict, destination: dict, day: str | None = None, modes=MODES, lon: float = 0.0) -> list[RouteTime]:
    """Every way between two points that Google has a route for, fastest first. One request per mode.

    A point is {"placeId": ...} or {"location": {"latLng": {...}}}. day is the
    trip day, YYYY-MM-DD, which transit timetables are read for. lon is the
    city's longitude, so the trip leaves around midday there. Needs GOOGLE_ROUTES_API_KEY.
    """
    found = [_route(origin, destination, mode, _midday(day, lon)) for mode in modes]
    return sorted((way for way in found if way), key=lambda way: way.minutes)


def _route(origin, destination, mode, departure) -> RouteTime | None:
    body = {"origin": origin, "destination": destination, "travelMode": mode}
    if mode == "TRANSIT":
        body["departureTime"] = departure
    response = requests.post(
        ROUTES_URL,
        headers={
            "X-Goog-Api-Key": _key("GOOGLE_ROUTES_API_KEY"),
            "X-Goog-FieldMask": "routes.duration,routes.travelAdvisory.transitFare",
            "Content-Type": "application/json",
        },
        json=body,
        timeout=30,
    )
    _raise_for_status(response, "Google Routes")
    found = response.json().get("routes") or []
    seconds = str(found[0].get("duration") or "") if found else ""
    if not seconds.endswith("s"):
        return None  # no route this way, such as no transit line
    fare = (found[0].get("travelAdvisory") or {}).get("transitFare") or {}
    price = int(fare.get("units") or 0) + int(fare.get("nanos") or 0) / 1e9
    return RouteTime(
        mode=mode,
        minutes=max(1, round(float(seconds[:-1]) / 60)),
        fare=f"{price:.2f} {fare.get('currencyCode', '')}".strip() if price else "",
    )


def _midday(day: str | None, lon: float) -> str:
    """Midday on the trip day as a UTC time for Google. Outside the timetables, the next same weekday stands in."""
    today = date.today()
    wanted = date.fromisoformat(day) if day else today + timedelta(days=1)
    if not today < wanted < today + timedelta(days=TIMETABLE_DAYS):
        wanted = today + timedelta(days=(wanted.weekday() - today.weekday() - 1) % 7 + 1)
    # ponytail: longitude gives local time within an hour or two, enough to land around midday. Add time zones if departure times matter.
    return f"{wanted.isoformat()}T{12 - round(lon / 15):02d}:00:00Z"


def ways_between(origin: str, destination: str) -> str:
    """Web pages about getting from one city to another: flights, trains, buses, and driving, with times and fares.

    Needs TAVILY_API_KEY. One search costs one of the 1,000 free credits a month.
    """
    response = requests.post(
        WEB_URL,
        headers={"Authorization": f"Bearer {_key('TAVILY_API_KEY')}"},
        json={
            "query": f"How long does it take and what does it cost to get from {origin} to {destination} by plane, train, bus and car?",
            "max_results": 5,
            "include_answer": True,
        },
        timeout=60,
    )
    _raise_for_status(response, "Tavily")
    found = response.json()
    pages = [f"{page['url']}\n{' '.join(page['content'].split())[:900]}" for page in found.get("results") or []]
    return "\n\n".join([f"Summary: {found.get('answer') or '(none)'}", *pages])


def stays(city, check_in, check_out) -> list[HotelStay]:
    """Named hotel stays, cheapest nightly rate first. Needs LITEAPI_KEY."""
    start, end = _dates(check_in, check_out)
    nights = (end - start).days
    if nights < 1:
        raise ValueError("check_out must be after check_in")
    where = str(city or "").strip()
    if not where:
        raise ValueError("a city is required")
    body = {
        "checkin": start.isoformat(),
        "checkout": end.isoformat(),
        "currency": "USD",
        "guestNationality": "US",
        "occupancies": [{"adults": 1}],
        "maxRatesPerHotel": 1,
        "limit": 20,
    }
    home = _home(where)
    body["latitude"], body["longitude"], body["radius"] = home["lat"], home["lon"], 8000
    response = requests.post(
        RATES_URL,
        headers={"X-API-Key": _key("LITEAPI_KEY"), "Content-Type": "application/json"},
        json=body,
        timeout=30,
    )
    _raise_for_status(response, "LiteAPI")
    payload = response.json()
    rates = payload.get("data")
    hotels = payload.get("hotels")
    if isinstance(rates, dict):
        hotels = rates.get("hotels") if hotels is None else hotels
        rates = rates.get("data")
    names = {}
    for hotel in hotels or []:
        if not isinstance(hotel, dict):
            continue
        hotel_id = str(hotel.get("id") or hotel.get("hotelId") or "").strip()
        name = " ".join(str(hotel.get("name") or "").split())
        if hotel_id and name:
            names[hotel_id] = name
    found = []
    saw_rate = False
    for hotel in rates or []:
        if not isinstance(hotel, dict):
            continue
        hotel_id = str(hotel.get("hotelId") or hotel.get("id") or "").strip()
        name = names.get(hotel_id) or " ".join(str(hotel.get("name") or "").split())
        for room in hotel.get("roomTypes") or []:
            for rate in room.get("rates") or []:
                totals = ((rate.get("retailRate") or {}).get("total") or [])
                if not totals or totals[0].get("amount") is None:
                    continue
                saw_rate = True
                if not name:
                    continue
                found.append(
                    HotelStay(
                        name=name,
                        nightly=round(float(totals[0]["amount"]) / nights, 2),
                        currency=str(totals[0].get("currency") or "USD"),
                    )
                )
    if saw_rate and not found:
        keys = ", ".join(str(key) for key in payload.keys())
        print(f"[live] LiteAPI rates have no hotel names, keys: {keys}", flush=True)
        raise RuntimeError(f"LiteAPI returned rates but no hotel names for {where}")
    if not found:
        raise RuntimeError(f"LiteAPI returned no hotel price for {where}")
    found.sort(key=lambda stay: (stay.nightly, stay.name))
    print(f"[live] {len(found)} named hotel rates in {where}", flush=True)
    return found


def _dates(start_date, end_date) -> tuple[date, date]:
    try:
        start = date.fromisoformat(str(start_date))
        end = date.fromisoformat(str(end_date))
    except ValueError as error:
        raise ValueError("dates must be YYYY-MM-DD") from error
    if end < start:
        raise ValueError("end_date is before start_date")
    return start, end


def _home(city: str) -> dict:
    """The city's entry in core/places.py, for its coordinates."""
    found = find_city(city)
    if found is None:
        raise ValueError(f"{city or 'the city'} is not in core/places.py")
    return found


def _key(name: str) -> str:
    load_dotenv()
    value = str(os.environ.get(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} is missing")
    return value


def _raise_for_status(response, source: str) -> None:
    if response.ok:
        return
    try:
        reason = response.json()["error"]["message"]  # how Google and Groq word it
    except (ValueError, KeyError, TypeError):
        reason = response.text[:200].strip()
    raise RuntimeError(f"{source} returned {response.status_code}: {reason}")
