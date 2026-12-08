"""The booking calendar: arrival windows, holds and confirmed visits.

- ``schedule``: which windows exist and which can be booked now (pure dates).
- ``sqlite``: the calendar in SQLite, with capacity enforced in transactions.
- ``store``: the interface the conversation uses, and its asyncio wrapper.
"""

from receptionist.calendar.models import (
    Appointment,
    AppointmentNotFound,
    CalendarError,
    Details,
    Hold,
    HoldExpired,
    HoldNotFound,
    OpenSlot,
    Slot,
    SlotTaken,
    SlotUnavailable,
)
from receptionist.calendar.schedule import Schedule
from receptionist.calendar.sqlite import SQLiteCalendarStore
from receptionist.calendar.store import AsyncCalendar, CalendarStore

__all__ = [
    "Appointment",
    "AppointmentNotFound",
    "AsyncCalendar",
    "CalendarError",
    "CalendarStore",
    "Details",
    "Hold",
    "HoldExpired",
    "HoldNotFound",
    "OpenSlot",
    "SQLiteCalendarStore",
    "Schedule",
    "Slot",
    "SlotTaken",
    "SlotUnavailable",
]
