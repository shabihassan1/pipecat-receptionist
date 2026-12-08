"""The calendar interface the conversation talks to, and its asyncio wrapper.

The bot never writes SQL. It talks to a ``CalendarStore``, so another backend
(Google Calendar, a field-service API) can replace SQLite later without
touching the conversation code.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from typing import Protocol

from receptionist.business import BookingRules
from receptionist.calendar.models import Appointment, Details, Hold, OpenSlot, Slot
from receptionist.calendar.schedule import Schedule


class CalendarStore(Protocol):
    """A calendar that hands out arrival windows without ever overbooking one.

    Every method is blocking. Each write is atomic: it either happens whole or
    not at all, and capacity is checked inside it, never before it.
    """

    rules: BookingRules
    schedule: Schedule

    def now(self) -> datetime: ...

    def open_slots(self, start_day: date, days: int) -> list[OpenSlot]: ...

    def hold(self, slot: Slot, call_id: str) -> Hold:
        """Raises ``SlotUnavailable`` or ``SlotTaken``."""
        ...

    def release(self, call_id: str) -> None: ...

    def confirm(self, hold_id: int, call_id: str, details: Details) -> Appointment:
        """Raises ``HoldNotFound`` or ``HoldExpired``."""
        ...

    def find(self, phone: str) -> list[Appointment]: ...

    def cancel(self, appointment_id: int) -> Appointment:
        """Raises ``AppointmentNotFound``."""
        ...

    def reschedule(self, appointment_id: int, new_hold_id: int, call_id: str) -> Appointment:
        """Raises ``AppointmentNotFound``, ``HoldNotFound`` or ``HoldExpired``."""
        ...


class AsyncCalendar:
    """Runs a blocking ``CalendarStore`` off the event loop.

    The event loop also carries the call's audio, so a database call must never
    block it, not even while waiting for another writer's lock. Each method runs
    in a worker thread with ``asyncio.to_thread``; the store opens a connection
    per call, so threads never share one.
    """

    def __init__(self, store: CalendarStore) -> None:
        self.store = store

    @property
    def rules(self) -> BookingRules:
        return self.store.rules

    @property
    def schedule(self) -> Schedule:
        return self.store.schedule

    def now(self) -> datetime:
        return self.store.now()

    async def open_slots(self, start_day: date, days: int) -> list[OpenSlot]:
        return await asyncio.to_thread(self.store.open_slots, start_day, days)

    async def hold(self, slot: Slot, call_id: str) -> Hold:
        return await asyncio.to_thread(self.store.hold, slot, call_id)

    async def release(self, call_id: str) -> None:
        await asyncio.to_thread(self.store.release, call_id)

    async def confirm(self, hold_id: int, call_id: str, details: Details) -> Appointment:
        return await asyncio.to_thread(self.store.confirm, hold_id, call_id, details)

    async def find(self, phone: str) -> list[Appointment]:
        return await asyncio.to_thread(self.store.find, phone)

    async def cancel(self, appointment_id: int) -> Appointment:
        return await asyncio.to_thread(self.store.cancel, appointment_id)

    async def reschedule(self, appointment_id: int, new_hold_id: int, call_id: str) -> Appointment:
        return await asyncio.to_thread(self.store.reschedule, appointment_id, new_hold_id, call_id)
