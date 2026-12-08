"""What the calendar hands out and stores, and the ways a booking can fail."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, order=True)
class Slot:
    """One arrival window, in the business's time zone."""

    start: datetime
    end: datetime

    @property
    def key(self) -> str:
        """The window's id: its local start, to the minute ("2026-12-09T08:00").

        This is what the LLM sees and passes back to pick a window. It is easy
        to check: the calendar only accepts a key that names a real window.
        """
        return self.start.strftime("%Y-%m-%dT%H:%M")


@dataclass(frozen=True)
class OpenSlot:
    """A window that still has room, and how many more visits it can take."""

    slot: Slot
    free: int


@dataclass(frozen=True)
class Hold:
    """A window reserved for one call while the caller confirms.

    It belongs to the call that placed it (``call_id``): only that call can
    confirm it. Once ``expires_at`` passes, the window counts as free again.
    """

    id: int
    slot: Slot
    call_id: str
    expires_at: datetime


@dataclass(frozen=True)
class Details:
    """Who the visit is for and what it is about."""

    name: str
    phone: str
    address: str
    issue: str


@dataclass(frozen=True)
class Appointment:
    """A confirmed (or cancelled) visit."""

    id: int
    slot: Slot
    status: str
    confirmation: str
    details: Details


class CalendarError(Exception):
    """Base class for booking failures the conversation can recover from."""


class SlotUnavailable(CalendarError):
    """The time asked for is not a bookable window: closed, too soon, too far out."""


class SlotTaken(CalendarError):
    """The window is a real one, but every technician in it is booked or held."""


class HoldNotFound(CalendarError):
    """No live hold with that id belongs to this call (never placed, or another call's)."""


class HoldExpired(CalendarError):
    """The hold ran out before it was confirmed, so the window may have gone."""


class AppointmentNotFound(CalendarError):
    """No confirmed appointment with that id."""
