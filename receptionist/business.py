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
class SilenceRules:
    """What Riley does when the caller says nothing.

    After ``ask_after_secs`` of quiet once Riley has finished speaking, she
    asks ``still_there``. She asks up to ``times`` times in a row, then says
    ``goodbye`` and hangs up. Any words from the caller start the count over.
    """

    ask_after_secs: float = 8.0
    times: int = 2
    still_there: str = "Are you still there?"
    goodbye: str = "I haven't heard anything, so I'll end the call now. Please call back any time."


@dataclass(frozen=True)
class TransferRules:
    """Handing the caller to a person.

    ``number`` is who a phone line would dial (phase 3). In the browser demo
    there is nobody to connect to, so after ``hold_message`` Riley says
    ``demo_message`` and ends the call. ``after_failed_turns`` caller turns in a
    row that Riley couldn't handle send the caller to a person too; 0 turns
    that off.
    """

    number: str
    hold_message: str = "Please hold while I connect you to our on-call team."
    demo_message: str = (
        "In this demo the transfer ends here. On a phone line, this connects you to the "
        "on-call plumber."
    )
    after_failed_turns: int = 2


@dataclass(frozen=True)
class CallHandling:
    """How Riley handles a real call: silence, transfers, checks and pauses."""

    transfer: TransferRules
    silence: SilenceRules = field(default_factory=SilenceRules)
    # Said when the caller has nothing else and Riley ends the call.
    goodbye: str = "Thanks for calling. Goodbye!"
    # Wrong confirmation codes allowed before Riley stops asking and offers a message.
    code_attempts: int = 3
    # While the caller gives a phone number, an address or a code, how long a
    # pause has to last before Riley takes the turn as finished. People pause
    # between groups of digits; elsewhere the usual end-of-turn detection runs.
    detail_pause_secs: float = 1.5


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
    calls: CallHandling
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
        calls=parse_call_handling(raw["call_handling"]),
        policies=list(raw.get("policies", [])),
    )


def _words(raw: dict[str, Any], key: str, default: str, where: str) -> str:
    value = raw.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise BusinessFileError(f"{where}.{key} must be some words to say, not {value!r}.")
    return " ".join(value.split())


def _number(raw: dict[str, Any], key: str, default: float, where: str, *, whole=False) -> float:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        raise BusinessFileError(f"{where}.{key} must be a number of zero or more, not {value!r}.")
    if whole and value != int(value):
        raise BusinessFileError(f"{where}.{key} must be a whole number, not {value!r}.")
    return value


def parse_call_handling(raw: Any) -> CallHandling:
    """Validate the ``call_handling`` section of the business file."""
    if not isinstance(raw, dict):
        raise BusinessFileError("call_handling must be a mapping.")
    silence_raw = raw.get("silence", {})
    transfer_raw = raw.get("transfer")
    if not isinstance(silence_raw, dict):
        raise BusinessFileError("call_handling.silence must be a mapping.")
    if not isinstance(transfer_raw, dict) or not str(transfer_raw.get("number", "")).strip():
        raise BusinessFileError(
            "call_handling.transfer needs a number: the on-call line a transfer goes to."
        )

    s, t = SilenceRules(), TransferRules(number="")
    where = "call_handling.silence"
    silence = SilenceRules(
        ask_after_secs=_number(silence_raw, "ask_after_secs", s.ask_after_secs, where),
        times=int(_number(silence_raw, "times", s.times, where, whole=True)),
        still_there=_words(silence_raw, "still_there", s.still_there, where),
        goodbye=_words(silence_raw, "goodbye", s.goodbye, where),
    )
    if silence.ask_after_secs and silence.ask_after_secs < 2:
        # Shorter than a breath: Riley would nag a caller who is thinking.
        raise BusinessFileError(f"{where}.ask_after_secs must be 0 (off) or at least 2.")
    where = "call_handling.transfer"
    transfer = TransferRules(
        number=str(transfer_raw["number"]).strip(),
        hold_message=_words(transfer_raw, "hold_message", t.hold_message, where),
        demo_message=_words(transfer_raw, "demo_message", t.demo_message, where),
        after_failed_turns=int(
            _number(transfer_raw, "after_failed_turns", t.after_failed_turns, where, whole=True)
        ),
    )
    c = CallHandling(transfer=transfer)
    attempts = int(_number(raw, "code_attempts", c.code_attempts, "call_handling", whole=True))
    if attempts < 1:
        raise BusinessFileError("call_handling.code_attempts must be at least 1.")
    pause = _number(raw, "detail_pause_secs", c.detail_pause_secs, "call_handling")
    if pause > 4:
        # Past this the caller hears nothing for so long that they repeat themselves.
        raise BusinessFileError("call_handling.detail_pause_secs must be 4 or less.")
    return CallHandling(
        transfer=transfer,
        silence=silence,
        goodbye=_words(raw, "goodbye", c.goodbye, "call_handling"),
        code_attempts=attempts,
        detail_pause_secs=pause,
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
