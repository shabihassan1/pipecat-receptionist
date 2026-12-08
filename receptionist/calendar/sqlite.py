"""The calendar, kept in a SQLite file.

How it stops double-booking
---------------------------
Checking that a window is free and then booking it is a race: on a voice call
there are 30 to 60 seconds of conversation between the two, and another caller
can take the window in between. So nothing here checks first and writes later.
Each change runs in one ``BEGIN IMMEDIATE`` transaction:

1. ``BEGIN IMMEDIATE`` takes SQLite's write lock at the start. A second writer
   waits (up to the busy timeout) instead of reading data that is about to
   change, so two transactions can never interleave.
2. Inside it, count the window's *active* visits: confirmed bookings plus
   holds that haven't expired.
3. Write only if that count is below the window's capacity, then commit.

The second caller's transaction starts after the first one commits, sees its
hold, and gets ``SlotTaken``. The race test in ``tests/test_calendar_race.py``
runs this with many threads at once and checks that exactly ``capacity`` win.

A hold expires by time alone. "Active" means "confirmed, or held with
``hold_expires_at`` in the future", so a hold left behind by a caller who hung
up stops counting by itself, and no cleanup job is needed.

As a second line of defense, a trigger makes the database itself refuse a
*confirmed* booking beyond capacity, whatever the code does.

Why a connection per call, in a thread
--------------------------------------
``sqlite3`` is blocking, and the bot runs on asyncio, which also moves the
caller's audio. A write can wait on the lock for a while, so every call runs in
a worker thread (``asyncio.to_thread``, see ``AsyncCalendar``), never on the
event loop. Each operation opens its own connection: a ``sqlite3`` connection
must not be shared between threads, and opening one costs well under a
millisecond. WAL mode lets reads go on while a write is in progress, and the
busy timeout makes a writer wait for the lock instead of failing at once.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from receptionist.business import BookingRules
from receptionist.calendar.codes import new_code
from receptionist.calendar.models import (
    Appointment,
    AppointmentNotFound,
    Details,
    Hold,
    HoldExpired,
    HoldNotFound,
    OpenSlot,
    Slot,
    SlotTaken,
)
from receptionist.calendar.schedule import Schedule

Clock = Callable[[], datetime]

# How long a writer waits for another writer's lock before giving up. Each
# transaction here takes well under a millisecond, so this is only reached if
# something is badly wrong.
BUSY_TIMEOUT_SECS = 5.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS appointments (
    id              INTEGER PRIMARY KEY,
    slot_start      TEXT NOT NULL,  -- business time zone, ISO 8601 with offset
    slot_end        TEXT NOT NULL,
    -- held: reserved while the caller confirms. released: the call let go
    -- of it. Both stop counting once released or past hold_expires_at.
    status          TEXT NOT NULL
                    CHECK (status IN ('held', 'confirmed', 'cancelled', 'released')),
    hold_expires_at TEXT,           -- UTC, ISO 8601; only for holds
    call_id         TEXT NOT NULL,  -- the call that placed the hold
    confirmation    TEXT UNIQUE,
    name            TEXT,
    phone           TEXT,
    address         TEXT,
    issue           TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    CHECK (status != 'held' OR hold_expires_at IS NOT NULL),
    CHECK (status != 'confirmed' OR (confirmation IS NOT NULL AND phone IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS appointments_by_slot ON appointments (slot_start, status);
CREATE INDEX IF NOT EXISTS appointments_by_phone ON appointments (phone, status);

-- The capacity the triggers enforce, copied from the business file on open.
CREATE TABLE IF NOT EXISTS calendar_settings (
    id       INTEGER PRIMARY KEY CHECK (id = 1),
    capacity INTEGER NOT NULL CHECK (capacity > 0)
);

-- The database's own guard: never more confirmed bookings in a window than
-- its capacity. Holds are left to the transactions, because whether a hold
-- has expired depends on the clock, which SQL can't see in tests.
CREATE TRIGGER IF NOT EXISTS confirmed_within_capacity_on_insert
BEFORE INSERT ON appointments
WHEN NEW.status = 'confirmed'
 AND (SELECT COUNT(*) FROM appointments
      WHERE slot_start = NEW.slot_start AND status = 'confirmed')
     >= (SELECT capacity FROM calendar_settings)
BEGIN
    SELECT RAISE(ABORT, 'window is at capacity');
END;

CREATE TRIGGER IF NOT EXISTS confirmed_within_capacity_on_update
BEFORE UPDATE OF status ON appointments
WHEN NEW.status = 'confirmed' AND OLD.status != 'confirmed'
 AND (SELECT COUNT(*) FROM appointments
      WHERE slot_start = NEW.slot_start AND status = 'confirmed' AND id != NEW.id)
     >= (SELECT capacity FROM calendar_settings)
BEGIN
    SELECT RAISE(ABORT, 'window is at capacity');
END;
"""

# A visit that takes up room in its window: booked, or held and not expired.
_ACTIVE = "(status = 'confirmed' OR (status = 'held' AND hold_expires_at > :now))"


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _iso_utc(moment: datetime) -> str:
    # Fixed-width UTC strings sort and compare correctly as text.
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


class SQLiteCalendarStore:
    """The ``CalendarStore`` interface on a SQLite file. See the module docstring."""

    def __init__(
        self,
        path: str | Path,
        rules: BookingRules,
        *,
        clock: Clock = _utc_now,
        busy_timeout_secs: float = BUSY_TIMEOUT_SECS,
    ) -> None:
        """Open (and on first use create) the calendar at ``path``.

        Args:
            path: The database file. Its folder is created if missing.
            rules: The business's booking rules: windows, capacity, holds.
            clock: Returns the current time, timezone-aware. Tests pass a fake
                one to expire holds without waiting.
            busy_timeout_secs: How long a writer waits for another's lock.
        """
        self.path = Path(path)
        self.rules = rules
        self.schedule = Schedule(rules)
        self._clock = clock
        self._busy_timeout_secs = busy_timeout_secs
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            # WAL is stored in the file, so setting it once is enough.
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT INTO calendar_settings (id, capacity) VALUES (1, ?) "
                "ON CONFLICT (id) DO UPDATE SET capacity = excluded.capacity",
                (rules.capacity,),
            )

    def now(self) -> datetime:
        """The current time, from the injected clock."""
        return self._clock()

    # --- Connections and transactions ------------------------------------

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        # isolation_level=None: no implicit transactions. Every transaction
        # here is begun explicitly, so it is clear where each one starts.
        conn = sqlite3.connect(self.path, timeout=self._busy_timeout_secs, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        """One all-or-nothing write that holds the write lock from its first statement."""
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    # --- Reading ----------------------------------------------------------

    def _active_counts(self, conn: sqlite3.Connection, slots: list[Slot]) -> dict[str, int]:
        if not slots:
            return {}
        starts = {slot.start.isoformat(): slot for slot in slots}
        marks = ", ".join(f":s{i}" for i in range(len(starts)))
        params: dict[str, str] = {f"s{i}": start for i, start in enumerate(starts)}
        params["now"] = _iso_utc(self.now())
        rows = conn.execute(
            f"SELECT slot_start, COUNT(*) FROM appointments "
            f"WHERE slot_start IN ({marks}) AND {_ACTIVE} GROUP BY slot_start",
            params,
        )
        return dict(rows.fetchall())

    def open_slots(self, start_day: date, days: int) -> list[OpenSlot]:
        """Windows with room left, from ``start_day`` on for ``days`` days, earliest first.

        Leaves out windows that start too soon or lie past the horizon. A
        window shown here can still be taken by another caller before this
        one picks it; ``hold`` is where that is decided.
        """
        candidates = self.schedule.bookable_windows(start_day, days, self.now())
        with self._connection() as conn:
            taken = self._active_counts(conn, candidates)
        result = []
        for slot in candidates:
            free = self.rules.capacity - taken.get(slot.start.isoformat(), 0)
            if free > 0:
                result.append(OpenSlot(slot, free))
        return result

    def find(self, phone: str) -> list[Appointment]:
        """Confirmed appointments that haven't started yet, for a phone number (ten digits)."""
        now = self.now()
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM appointments WHERE phone = ? AND status = 'confirmed' "
                "ORDER BY slot_start",
                (phone,),
            ).fetchall()
        appointments = [self._appointment(row) for row in rows]
        # A visit that has started can't be changed over the phone: the
        # technician may already be on the way.
        return [a for a in appointments if a.slot.start > now]

    # --- Writing ----------------------------------------------------------

    def hold(self, slot: Slot, call_id: str) -> Hold:
        """Reserve one place in a window for this call, for the hold duration.

        A call holds at most one window: holding a new one releases the call's
        previous hold, so a caller who changes their mind doesn't keep two
        windows from other callers.

        Raises:
            SlotUnavailable: if the window can't be booked (closed, too soon,
                beyond the horizon, or not a real window).
            SlotTaken: if the window is full. The call's previous hold, if
                any, is kept.
        """
        now = self.now()
        self.schedule.check_bookable(slot, now)
        params = {"start": slot.start.isoformat(), "call": call_id, "now": _iso_utc(now)}
        with self._write() as conn:
            # This call's own live hold on this window doesn't block it: it is
            # about to be released and replaced.
            (taken,) = conn.execute(
                f"SELECT COUNT(*) FROM appointments WHERE slot_start = :start AND {_ACTIVE} "
                "AND NOT (status = 'held' AND call_id = :call)",
                params,
            ).fetchone()
            if taken >= self.rules.capacity:
                raise SlotTaken(f"{slot.key} is fully booked")
            conn.execute(
                "UPDATE appointments SET status = 'released', updated_at = :now "
                "WHERE call_id = :call AND status = 'held' AND hold_expires_at > :now",
                params,
            )
            expires_at = now + self.rules.hold_duration
            cursor = conn.execute(
                "INSERT INTO appointments (slot_start, slot_end, status, hold_expires_at, "
                "call_id, created_at, updated_at) VALUES (?, ?, 'held', ?, ?, ?, ?)",
                (
                    slot.start.isoformat(),
                    slot.end.isoformat(),
                    _iso_utc(expires_at),
                    call_id,
                    _iso_utc(now),
                    _iso_utc(now),
                ),
            )
            hold_id = cursor.lastrowid
        assert hold_id is not None
        return Hold(hold_id, slot, call_id, expires_at)

    def release(self, call_id: str) -> None:
        """Free this call's live hold now, rather than when it expires (e.g. on hang-up)."""
        now = _iso_utc(self.now())
        with self._write() as conn:
            conn.execute(
                "UPDATE appointments SET status = 'released', updated_at = :now "
                "WHERE call_id = :call AND status = 'held' AND hold_expires_at > :now",
                {"call": call_id, "now": now},
            )

    def _live_hold(self, conn: sqlite3.Connection, hold_id: int, call_id: str) -> sqlite3.Row:
        """The hold, if it belongs to this call and is still live; raises otherwise."""
        row = conn.execute("SELECT * FROM appointments WHERE id = ?", (hold_id,)).fetchone()
        # Another call's hold looks exactly like no hold: a call can't learn
        # about, or confirm, a window someone else is holding.
        if row is None or row["call_id"] != call_id or row["status"] != "held":
            raise HoldNotFound(f"no hold {hold_id} for this call")
        if row["hold_expires_at"] <= _iso_utc(self.now()):
            raise HoldExpired(f"hold {hold_id} expired")
        return row

    def _unique_code(self, conn: sqlite3.Connection) -> str:
        while True:
            code = new_code()
            used = conn.execute("SELECT 1 FROM appointments WHERE confirmation = ?", (code,))
            if used.fetchone() is None:
                return code

    def _confirm_row(
        self, conn: sqlite3.Connection, hold_id: int, details: Details, now: datetime
    ) -> None:
        try:
            self._update_to_confirmed(conn, hold_id, details, now)
        except sqlite3.IntegrityError as e:
            # The trigger refused: the window already has its full count of
            # confirmed visits. Only possible if the capacity was lowered while
            # holds were live, but it is still a window that's taken.
            if "capacity" in str(e):
                raise SlotTaken(f"hold {hold_id}: the window is at capacity") from e
            raise

    def _update_to_confirmed(
        self, conn: sqlite3.Connection, hold_id: int, details: Details, now: datetime
    ) -> None:
        conn.execute(
            "UPDATE appointments SET status = 'confirmed', hold_expires_at = NULL, "
            "confirmation = ?, name = ?, phone = ?, address = ?, issue = ?, updated_at = ? "
            "WHERE id = ?",
            (
                self._unique_code(conn),
                details.name,
                details.phone,
                details.address,
                details.issue,
                _iso_utc(now),
                hold_id,
            ),
        )

    def confirm(self, hold_id: int, call_id: str, details: Details) -> Appointment:
        """Turn this call's live hold into a booking, with a new confirmation code.

        The hold already counts against the window's capacity, so confirming
        it can't overbook. It only has to be this call's, and still live.

        Raises:
            HoldNotFound: if the hold isn't this call's, or isn't held anymore.
            HoldExpired: if the hold ran out; the window may have gone since.
            SlotTaken: if the window was full anyway (the capacity was lowered).
        """
        now = self.now()
        with self._write() as conn:
            self._live_hold(conn, hold_id, call_id)
            self._confirm_row(conn, hold_id, details, now)
            row = conn.execute("SELECT * FROM appointments WHERE id = ?", (hold_id,)).fetchone()
        return self._appointment(row)

    def _confirmed(self, conn: sqlite3.Connection, appointment_id: int) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM appointments WHERE id = ? AND status = 'confirmed'", (appointment_id,)
        ).fetchone()
        if row is None:
            raise AppointmentNotFound(f"no confirmed appointment {appointment_id}")
        return row

    def cancel(self, appointment_id: int) -> Appointment:
        """Cancel a confirmed appointment, freeing its place in the window.

        Raises:
            AppointmentNotFound: if there is no such confirmed appointment.
        """
        now = _iso_utc(self.now())
        with self._write() as conn:
            self._confirmed(conn, appointment_id)
            conn.execute(
                "UPDATE appointments SET status = 'cancelled', updated_at = ? WHERE id = ?",
                (now, appointment_id),
            )
            row = conn.execute(
                "SELECT * FROM appointments WHERE id = ?", (appointment_id,)
            ).fetchone()
        return self._appointment(row)

    def reschedule(self, appointment_id: int, new_hold_id: int, call_id: str) -> Appointment:
        """Move a booking to the window this call holds, in one transaction.

        The new window was held first (so it can't be lost while the caller
        decides), and here the hold is confirmed and the old booking cancelled
        together. If anything fails, neither happens: the caller never ends up
        with two bookings, or none.

        Raises:
            AppointmentNotFound: if the old appointment isn't confirmed.
            HoldNotFound, HoldExpired: as for ``confirm``.
        """
        now = self.now()
        with self._write() as conn:
            old = self._confirmed(conn, appointment_id)
            self._live_hold(conn, new_hold_id, call_id)
            details = Details(old["name"], old["phone"], old["address"], old["issue"])
            self._confirm_row(conn, new_hold_id, details, now)
            conn.execute(
                "UPDATE appointments SET status = 'cancelled', updated_at = ? WHERE id = ?",
                (_iso_utc(now), appointment_id),
            )
            row = conn.execute("SELECT * FROM appointments WHERE id = ?", (new_hold_id,)).fetchone()
        return self._appointment(row)

    # --- Rows to objects --------------------------------------------------

    def _appointment(self, row: sqlite3.Row) -> Appointment:
        zone = self.rules.time_zone
        slot = Slot(
            datetime.fromisoformat(row["slot_start"]).astimezone(zone),
            datetime.fromisoformat(row["slot_end"]).astimezone(zone),
        )
        details = Details(row["name"], row["phone"], row["address"], row["issue"])
        return Appointment(row["id"], slot, row["status"], row["confirmation"], details)
