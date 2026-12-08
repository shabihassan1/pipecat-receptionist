"""Helpers shared by the calendar and booking tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from receptionist.calendar import Details

CHICAGO = ZoneInfo("America/Chicago")

# Tuesday 8 December 2026, 7:00 AM at the business. With a two-hour lead time
# the first bookable window today is 10 to 12.
START = datetime(2026, 12, 8, 7, 0, tzinfo=CHICAGO)


class FakeClock:
    """A clock that only moves when a test moves it."""

    def __init__(self, now: datetime = START) -> None:
        self.now = now.astimezone(UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


def local(day: int, hour: int) -> datetime:
    """A December 2026 time at the business."""
    return datetime(2026, 12, day, hour, 0, tzinfo=CHICAGO)


def details(name: str = "Dana Whitfield", phone: str = "5550142233") -> Details:
    return Details(name=name, phone=phone, address="12 Alder Way, Elm Grove", issue="Leaky tap")
