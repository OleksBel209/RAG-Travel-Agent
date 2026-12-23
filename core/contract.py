"""The shared types: what a traveler asked for, the plan they got, and one parsed chat message.

Constraints is the filter input. ParsedRequest also keeps soft phrases and
assumptions, for one city. Request is a whole message: one part per city, and
per traveler when several people state their own wishes. Trip is one city's
plan, passed from step to step. Message is what the chat reads from each line.
"""

from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def iso_date(value: str | None) -> str | None:
    """A YYYY-MM-DD string, or None for an empty value. Anything else is an error."""
    if value is None or not value.strip():
        return None
    return date.fromisoformat(value.strip()).isoformat()


class Constraints(BaseModel):
    """Hard constraints taken from one user sentence. Null means unset."""

    model_config = ConfigDict(extra="forbid")

    cost_level_max: int | None = Field(
        default=None,
        ge=1,
        le=3,
        description="1 cheap/budget/affordable, 2 mid-range. Null when the user states no budget.",
    )
    month: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description=(
            "Month for temp_1..temp_12. A named month is that number. "
            "A season uses its middle month: winter 1, spring 4, summer 7, fall 10."
        ),
    )
    min_temp_c: int | None = Field(
        default=None,
        description="Lower bound in °C. warm is 18, hot is 24, mild is 10.",
    )
    max_temp_c: int | None = Field(
        default=None,
        description="Upper bound in °C. mild is 22, not hot is 24.",
    )
    needs_transit: bool | None = Field(
        default=None,
        description="True for good transit or no car. Null when transit is unstated.",
    )
    destination: str | None = Field(
        default=None,
        description="The city the user named. Null unless they named one.",
    )
    start_date: str | None = Field(
        default=None,
        description="First day of the trip, YYYY-MM-DD. Null unless the sentence gives a day.",
    )
    end_date: str | None = Field(
        default=None,
        description="Last day of the trip, YYYY-MM-DD. Null unless the sentence gives one.",
    )
    trip_days: int | None = Field(
        default=None,
        ge=1,
        description="Trip length in days, such as 5 for '5 days' or 7 for 'a week'. Null unless the user gives a length.",
    )

    @field_validator("destination")
    @classmethod
    def empty_destination_is_unset(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("start_date", "end_date")
    @classmethod
    def dates_are_iso(cls, value: str | None) -> str | None:
        return iso_date(value)

    @model_validator(mode="after")
    def temperature_order(self):
        if (
            self.min_temp_c is not None
            and self.max_temp_c is not None
            and self.min_temp_c > self.max_temp_c
        ):
            raise ValueError("min_temp_c is above max_temp_c")
        return self

    @model_validator(mode="after")
    def dates_in_order(self):
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("end_date is before start_date")
        # A start date also sets the month the temperature filter checks.
        if self.start_date and self.month is None:
            self.month = int(self.start_date[5:7])
        # A start and a length give the last day: Dec 15 for 3 days ends Dec 17.
        if self.start_date and self.trip_days and not self.end_date:
            self.end_date = (date.fromisoformat(self.start_date) + timedelta(days=self.trip_days - 1)).isoformat()
        # Dates win over a stated length: Dec 15 to Dec 25 is 11 days.
        if self.start_date and self.end_date:
            self.trip_days = (date.fromisoformat(self.end_date) - date.fromisoformat(self.start_date)).days + 1
        return self


class ParsedRequest(BaseModel):
    """One city's request. hard is the filter input. Each soft phrase gets its own search."""

    model_config = ConfigDict(extra="forbid")

    hard: Constraints = Field(default_factory=Constraints)
    soft: list[str] = Field(
        default_factory=list,
        description="What the traveler wants, one short phrase each, such as 'art museums' or 'nice dinner'.",
    )
    avoid: list[str] = Field(
        default_factory=list,
        description="What the traveler does not want, without the 'not', such as 'touristy'.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Notes the itinerary can mention, such as 'winter was read as January.'",
    )

    @field_validator("soft", "avoid", "assumptions")
    @classmethod
    def strip_notes(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()]


class Part(ParsedRequest):
    """One city of a request, for one traveler."""

    traveler: str = Field(
        default="",
        description="Whose request this is, when several people each state their own. Empty otherwise.",
    )


class Request(BaseModel):
    """Everything one message asks for: one part per city, in visiting order, and per traveler."""

    model_config = ConfigDict(extra="forbid")

    parts: list[Part] = Field(default_factory=list)


class Stop(BaseModel):
    """One place a plan sends the visitor to."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="The place, spelled as in the plan, without a 'Suggestion:' label.")
    day: int = Field(default=1, description="The plan's day number for the place. 1 when the plan has no days.")


class Plan(BaseModel):
    """A written plan and the stops it names, from the same Groq call."""

    model_config = ConfigDict(extra="forbid")

    itinerary: str = Field(description="The plan text shown to the traveler.")
    stops: list[Stop] = Field(
        default_factory=list,
        description=(
            "Every place the plan tells the visitor to go, in the order it visits them. "
            "Places to eat count. Not the destination city, or generic words such as lunch."
        ),
    )


class MessageKind(BaseModel):
    """What a message is for. Its own class only so that Groq decides this before it fills in the rest."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["new_trip", "change", "question", "approve", "reject", "recall", "other"]
    request: str | None = Field(
        default=None,
        description="Only for a new_trip that builds on the current trip: the whole new request as one sentence.",
    )


class Change(BaseModel):
    """What a message changes in one city, or asks about it."""

    model_config = ConfigDict(extra="forbid")

    change_type: Literal["weather", "closure", "delay", "dates", "travel", "other"] | None = Field(
        default=None,
        description="What kind of change, or what a question asks about: weather, travel time, or closure for opening hours. Null for other kinds.",
    )
    city: str | None = Field(
        default=None,
        description="The city a question or a change is about. Null when the message does not say.",
    )
    what: str = Field(
        default="",
        description="The change in a few words, such as 'storm' or 'Prado closed'. Empty unless kind is change.",
    )
    dates: list[str] = Field(
        default_factory=list,
        description="Days the change affects or the question asks about, YYYY-MM-DD.",
    )
    stops: list[str] = Field(
        default_factory=list,
        description="Stops the change names, spelled as in the plan.",
    )
    new_start_date: str | None = Field(
        default=None,
        description="The trip's new first day, YYYY-MM-DD. Null unless the dates move.",
    )
    new_end_date: str | None = Field(
        default=None,
        description="The trip's new last day, YYYY-MM-DD. Null unless the dates move.",
    )
    new_trip_days: int | None = Field(
        default=None,
        ge=1,
        description="The trip's new length in days, such as 4 for 'make it 4 days'. Null unless the length changes.",
    )
    @field_validator("dates")
    @classmethod
    def dates_are_iso(cls, value: list[str]) -> list[str]:
        return sorted({iso_date(item) for item in value if item and item.strip()})

    @field_validator("new_start_date", "new_end_date")
    @classmethod
    def new_dates_are_iso(cls, value: str | None) -> str | None:
        return iso_date(value)

    @field_validator("stops")
    @classmethod
    def strip_stops(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()]

    @field_validator("city")
    @classmethod
    def empty_city_is_unset(cls, value: str | None) -> str | None:
        return (value or "").strip() or None


class Message(Change, MessageKind):
    """One chat message. The change fields are set only for kind "change" and "question", and are about the first city."""

    more: list[Change] = Field(
        default_factory=list,
        description="The same for every other city the message changes or asks about. Empty when it is about one city.",
    )
    version: int | None = Field(
        default=None,
        ge=1,
        description="The decided version of the plan the message goes back to, from the numbered list. Null unless it goes back.",
    )
    reply: str = Field(
        default="",
        description=(
            "What to say back to the traveler, in one or two short sentences. "
            "Empty for new_trip, question, and a change to the current trip."
        ),
    )

    def per_city(self) -> list["Message"]:
        """One message for each city it is about, each with only that city's part."""
        rest = [Message(kind=self.kind, **change.model_dump()) for change in self.more]
        return [self.model_copy(update={"more": []}), *rest]


class Trip(BaseModel):
    """One city's plan. Every step takes it and returns a copy with its own part filled in.

    A trip to several cities is a list of these, one per city, in visiting order.
    """

    model_config = ConfigDict(extra="forbid")

    sentence: str
    parsed: ParsedRequest
    destination: str
    itinerary: str
    # The places the plan names, listed by the writer in the same call.
    stops: list[Stop] = Field(default_factory=list)
    # The day the traveler moves on to the next city, which is also hotel checkout. None for the last city.
    leave_date: str | None = None
    # Lines shown with the plan: ways to get here from the city before, and travel times between stops.
    arrive: list[str] = Field(default_factory=list)
    around: list[str] = Field(default_factory=list)
    event: str = ""
    change: Message | None = None
    # The conversation so far, for disrupt. Never saved.
    context: str = Field(default="", exclude=True)
    # What the live checks found, for the closing paragraph. Never saved.
    checks: list[str] = Field(default_factory=list, exclude=True)
