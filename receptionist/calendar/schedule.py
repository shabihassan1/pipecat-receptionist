"""Which arrival windows exist, and which of them can be booked right now.

This is pure date arithmetic on the business's booking rules, with no
database: the windows are computed, never stored. Only the bookings are.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

from receptionist.business import BookingRules
from receptionist.calendar.models import Slot, SlotUnavailable


class Schedule:
    """The arrival windows the booking rules describe."""

    def __init__(self, rules: BookingRules) -> None:
        self.rules = rules

    def local(self, moment: datetime) -> datetime:
        """A moment in the business's time zone."""
        return moment.astimezone(self.rules.time_zone)

    def today(self, now: datetime) -> date:
        return self.local(now).date()

    def last_bookable_day(self, now: datetime) -> date:
        """The horizon counts today as day one: 14 days is today and the next 13."""
        return self.today(now) + timedelta(days=self.rules.horizon_days - 1)

    def windows_on(self, day: date) -> list[Slot]:
        """Every window on a day, bookable or not. Empty on a closed day."""
        hours = self.rules.days.get(day.weekday())
        if hours is None:
            return []
        zone = self.rules.time_zone
        start = datetime.combine(day, hours.first_start, tzinfo=zone)
        last_end = datetime.combine(day, hours.last_end, tzinfo=zone)
        windows = []
        while start + self.rules.window <= last_end:
            windows.append(Slot(start, start + self.rules.window))
            start += self.rules.window
        return windows

    def slot_for_key(self, key: str) -> Slot:
        """The window whose id is ``key`` ("2026-12-09T08:00").

        Raises:
            SlotUnavailable: if the key is malformed or names no window, for
                example 9:00 when windows start at 8:00 and 10:00.
        """
        try:
            start = datetime.strptime(key.strip(), "%Y-%m-%dT%H:%M")
        except (ValueError, AttributeError):
            raise SlotUnavailable(f"{key!r} is not a window id like 2026-12-09T08:00") from None
        for slot in self.windows_on(start.date()):
            if slot.start.replace(tzinfo=None) == start:
                return slot
        raise SlotUnavailable(f"no arrival window starts at {key}")

    def check_bookable(self, slot: Slot, now: datetime) -> None:
        """Raise ``SlotUnavailable`` unless the window can be booked at ``now``.

        A window must be a real one (from the rules, not made up), start at
        least the lead time from now, and fall inside the booking horizon.
        """
        if slot not in self.windows_on(self.local(slot.start).date()):
            raise SlotUnavailable(f"{slot.key} is not an arrival window")
        if slot.start < now + self.rules.lead_time:
            raise SlotUnavailable(f"{slot.key} starts too soon to send a technician")
        if self.local(slot.start).date() > self.last_bookable_day(now):
            raise SlotUnavailable(f"{slot.key} is beyond the {self.rules.horizon_days}-day horizon")

    def bookable_windows(self, first_day: date, days: int, now: datetime) -> list[Slot]:
        """The windows from ``first_day`` on, for ``days`` days, that can be booked at ``now``.

        Ignores other bookings: the calendar checks capacity.
        """
        first_day = max(first_day, self.today(now))
        last_day = min(first_day + timedelta(days=days - 1), self.last_bookable_day(now))
        windows = []
        day = first_day
        while day <= last_day:
            windows += [s for s in self.windows_on(day) if s.start >= now + self.rules.lead_time]
            day += timedelta(days=1)
        return windows
