"""The business the receptionist answers for, loaded from a YAML file.

The file is the single source of truth for facts the bot may state. The
prompt renders it verbatim-ish, so anything not in the file is something the
bot should not claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


@dataclass(frozen=True)
class OpeningHours:
    days: str
    open: str | None = None
    close: str | None = None
    closed: bool = False

    def describe(self) -> str:
        if self.closed:
            return f"{self.days}: closed"
        return f"{self.days}: {self.open} to {self.close}"


@dataclass(frozen=True)
class Service:
    name: str
    price: str


@dataclass(frozen=True)
class ServiceArea:
    summary: str
    towns: list[str]
    outside_area: str = ""


@dataclass(frozen=True)
class EmergencyPolicy:
    available: bool
    hours: str = ""
    surcharge: str = ""
    counts_as_emergency: list[str] = field(default_factory=list)
    caller_safety: str = ""


@dataclass(frozen=True)
class BookingDay:
    """When arrival windows run on one weekday: the first starts at ``first_start``,
    the last ends at ``last_end``."""

    first_start: time
    last_end: time


@dataclass(frozen=True)
class BookingRules:
    """How the calendar hands out visits.

    A visit is booked into an arrival window ("between 8 and 10"), the way
    trades book: the technician arrives some time in it. Several technicians
    can work the same window, so each window has a capacity, and the calendar
    never books more visits into it than that.
    """

    time_zone: ZoneInfo
    # Weekday (0 = Monday) to that day's windows. A missing day is closed.
    days: dict[int, BookingDay]
    window: timedelta = timedelta(hours=2)
    # How many visits one window can take: the technicians working it.
    capacity: int = 2
    # How far ahead callers can book, counting today as day one.
    horizon_days: int = 14
    # The earliest a booked window may start, measured from now, so a
    # technician has time to get there.
    lead_time: timedelta = timedelta(hours=2)
    # How long a picked window stays reserved for a caller who hasn't
    # confirmed yet. After that it is free again, with no cleanup job.
    hold_duration: timedelta = timedelta(minutes=5)


@dataclass(frozen=True)
class Business:
    name: str
    receptionist_name: str
    phone: str
    address: str
    greeting: str
    hours: list[OpeningHours]
    service_area: ServiceArea
    services: list[Service]
    emergency: EmergencyPolicy
    booking: BookingRules
    website: str = ""
    pricing_notes: list[str] = field(default_factory=list)
    policies: list[str] = field(default_factory=list)


class BusinessFileError(ValueError):
    """Raised when the business file is missing required fields or has invalid values."""


def load_business(path: str | Path) -> Business:
    """Load and validate a business description from a YAML file."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise BusinessFileError(f"{path} must contain a YAML mapping.")
    try:
        return _parse(raw)
    except (KeyError, TypeError) as e:
        raise BusinessFileError(f"{path} is missing or has an invalid field: {e}") from e


def _parse(raw: dict[str, Any]) -> Business:
    return Business(
        name=raw["name"],
        receptionist_name=raw["receptionist_name"],
        phone=str(raw["phone"]),
        address=raw["address"],
        website=raw.get("website", ""),
        greeting=raw["greeting"].strip(),
        hours=[OpeningHours(**h) for h in raw["hours"]],
        service_area=ServiceArea(**raw["service_area"]),
        services=[Service(**s) for s in raw["services"]],
        pricing_notes=list(raw.get("pricing_notes", [])),
        emergency=EmergencyPolicy(**raw["emergency"]),
        booking=parse_booking_rules(raw["booking"]),
        policies=list(raw.get("policies", [])),
    )


def _clock_time(value: Any, where: str) -> time:
    """Parse a time of day written like the opening hours: "8:00 AM"."""
    try:
        return datetime.strptime(str(value).strip(), "%I:%M %p").time()
    except ValueError:
        raise BusinessFileError(f"{where}: {value!r} is not a time like '8:00 AM'.") from None


def _positive(raw: dict[str, Any], key: str, default: float, *, allow_zero: bool = False) -> float:
    value = raw.get(key, default)
    # bool is an int in Python; "yes" is not a number of hours.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise BusinessFileError(f"booking.{key} must be a number, not {value!r}.")
    if value < 0 or (value == 0 and not allow_zero):
        raise BusinessFileError(f"booking.{key} must be greater than zero, not {value!r}.")
    return value


def parse_booking_rules(raw: Any) -> BookingRules:
    """Validate the ``booking`` section of the business file.

    Every rule is checked here, at startup, so a typo fails with a clear
    message instead of producing odd windows in the middle of a call.
    """
    if not isinstance(raw, dict):
        raise BusinessFileError("booking must be a mapping.")
    try:
        zone = ZoneInfo(str(raw["time_zone"]))
    except (ZoneInfoNotFoundError, ValueError):
        raise BusinessFileError(
            f"booking.time_zone {raw['time_zone']!r} is not a time zone name like "
            "'America/Chicago'."
        ) from None

    window = timedelta(hours=_positive(raw, "window_hours", 2))
    capacity = _positive(raw, "technicians_per_window", 2)
    horizon = _positive(raw, "horizon_days", 14)
    if capacity != int(capacity) or horizon != int(horizon):
        raise BusinessFileError("booking.technicians_per_window and horizon_days must be whole.")

    windows = raw["windows"]
    if not isinstance(windows, dict):
        raise BusinessFileError("booking.windows must map weekdays to their hours.")
    days: dict[int, BookingDay] = {}
    for name, hours in windows.items():
        weekday = str(name).lower()
        if weekday not in WEEKDAYS:
            raise BusinessFileError(f"booking.windows: {name!r} is not a weekday.")
        if hours == "closed":
            continue
        where = f"booking.windows.{weekday}"
        if not isinstance(hours, dict) or set(hours) != {"from", "until"}:
            raise BusinessFileError(f"{where} must be 'closed' or have 'from' and 'until'.")
        first, last = _clock_time(hours["from"], where), _clock_time(hours["until"], where)
        span = datetime.combine(datetime.min, last) - datetime.combine(datetime.min, first)
        if span <= timedelta(0) or span % window:
            raise BusinessFileError(
                f"{where}: {hours['from']} to {hours['until']} must be a whole number of "
                f"{window.total_seconds() / 3600:g}-hour windows."
            )
        days[WEEKDAYS.index(weekday)] = BookingDay(first, last)
    if not days:
        raise BusinessFileError("booking.windows has no open day, so nothing could be booked.")

    return BookingRules(
        time_zone=zone,
        days=days,
        window=window,
        capacity=int(capacity),
        horizon_days=int(horizon),
        lead_time=timedelta(hours=_positive(raw, "lead_time_hours", 2, allow_zero=True)),
        hold_duration=timedelta(minutes=_positive(raw, "hold_minutes", 5)),
    )
