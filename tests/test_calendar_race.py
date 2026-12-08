"""The headline test: two callers can never get the same place in a window.

Many callers try to take the last free places in one window at the same
moment, each on its own database connection, as separate calls would. Every
round, exactly as many succeed as there were free places; the rest are told
the window is taken. The rounds run with threads, with asyncio tasks (the way
the bot calls the calendar), and with separate processes.

A race test that always passes might just not be racing. So the last test runs
the same contest against a deliberately broken calendar that checks first and
writes later, and shows that it does overbook.
"""

from __future__ import annotations

import asyncio
import multiprocessing
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from functools import partial

from support import FakeClock, details

from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar, CalendarError, SlotTaken, SQLiteCalendarStore
from receptionist.config import DEFAULT_BUSINESS_FILE

CALLERS = 16
ROUNDS = 40


def contest(attempts: list[Callable[[], object]]) -> list[object]:
    """Run every attempt in its own thread, all released at the same instant.

    Returns each attempt's result, or the ``CalendarError`` it raised.
    """
    barrier = threading.Barrier(len(attempts))
    results: list[object] = [None] * len(attempts)

    def run(i: int) -> None:
        barrier.wait()
        try:
            results[i] = attempts[i]()
        except CalendarError as e:
            results[i] = e

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(attempts))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def winners(results: list[object]) -> int:
    """How many attempts succeeded. Anything other than a refusal fails the test."""
    for result in results:
        assert result is not None, "an attempt never finished"
        if isinstance(result, BaseException) and not isinstance(result, CalendarError):
            raise result
    return sum(not isinstance(r, CalendarError) for r in results)


def confirmed_in(store: SQLiteCalendarStore, slot) -> int:
    with store._connection() as conn:
        (count,) = conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE slot_start = ? AND status = 'confirmed'",
            (slot.start.isoformat(),),
        ).fetchone()
    return count


def windows_for_rounds(store: SQLiteCalendarStore, rounds: int):
    """A different window for every round, all of them bookable now."""
    windows = store.schedule.bookable_windows(store.now().date(), 14, store.now())
    assert len(windows) >= rounds
    return windows[:rounds]


def test_only_the_free_places_are_held_when_many_callers_race(tmp_path, rules, clock):
    path = tmp_path / "calendar.db"
    setup = SQLiteCalendarStore(path, rules, clock=clock)

    for round_number, slot in enumerate(windows_for_rounds(setup, ROUNDS)):
        # Half the rounds start with one place already booked, so the callers
        # race for the very last place.
        booked = round_number % 2
        for i in range(booked):
            hold = setup.hold(slot, f"earlier-{round_number}-{i}")
            setup.confirm(hold.id, hold.call_id, details())

        # Each caller gets its own store object: nothing is shared but the file.
        stores = [SQLiteCalendarStore(path, rules, clock=clock) for _ in range(CALLERS)]
        results = contest(
            [partial(s.hold, slot, f"call-{round_number}-{i}") for i, s in enumerate(stores)]
        )

        assert winners(results) == rules.capacity - booked, f"round {round_number}"
        # Every winner can confirm, and the window ends up exactly full.
        for hold in results:
            if not isinstance(hold, CalendarError):
                setup.confirm(hold.id, hold.call_id, details())
        assert confirmed_in(setup, slot) == rules.capacity


def test_expired_holders_and_new_callers_racing_never_overbook(tmp_path, rules, clock):
    # Holds that expired free their places. When new callers race for those
    # places while the old holders try to confirm, the new callers get them
    # and the expired holders are refused, so the window can't overfill.
    path = tmp_path / "calendar.db"
    setup = SQLiteCalendarStore(path, rules, clock=clock)

    for round_number, slot in enumerate(windows_for_rounds(setup, ROUNDS // 2)):
        stale = [setup.hold(slot, f"stale-{round_number}-{i}") for i in range(rules.capacity)]
        clock.advance(minutes=6)
        attempts = [partial(setup.confirm, h.id, h.call_id, details()) for h in stale]
        attempts += [partial(setup.hold, slot, f"new-{round_number}-{i}") for i in range(8)]

        results = contest(attempts)

        assert winners(results[: len(stale)]) == 0
        assert winners(results[len(stale) :]) == rules.capacity
        # Rewind, so every round's window is still bookable.
        clock.advance(minutes=-6)


def test_asyncio_tasks_racing_through_the_bots_wrapper(tmp_path, rules, clock):
    # This is how the bot calls the calendar: from asyncio, each call moved to
    # a worker thread. Many tool calls at once still get exactly the free places.
    path = tmp_path / "calendar.db"
    setup = SQLiteCalendarStore(path, rules, clock=clock)

    async def race(slot, round_number):
        calendars = [
            AsyncCalendar(SQLiteCalendarStore(path, rules, clock=clock)) for _ in range(CALLERS)
        ]
        attempts = [c.hold(slot, f"task-{round_number}-{i}") for i, c in enumerate(calendars)]
        return await asyncio.gather(*attempts, return_exceptions=True)

    for round_number, slot in enumerate(windows_for_rounds(setup, ROUNDS // 2)):
        results = asyncio.run(race(slot, round_number))
        assert winners(results) == rules.capacity, f"round {round_number}"


PROCESSES = 6
PROCESS_ROUNDS = 20


def _process_caller(path, caller, keys, barrier, wins) -> None:
    """One caller in its own process: tries every round's window, in step with the others."""
    rules = load_business(DEFAULT_BUSINESS_FILE).booking
    store = SQLiteCalendarStore(path, rules, clock=FakeClock())
    for round_number, key in enumerate(keys):
        slot = store.schedule.slot_for_key(key)
        barrier.wait()
        try:
            store.hold(slot, f"process-{caller}")
            wins.append(round_number)
        except SlotTaken:
            pass


def test_separate_processes_racing_for_one_window(tmp_path, rules, clock):
    # Two bot processes on one machine share nothing but the database file;
    # SQLite's file lock is what keeps them apart.
    path = tmp_path / "calendar.db"
    setup = SQLiteCalendarStore(path, rules, clock=clock)
    keys = [slot.key for slot in windows_for_rounds(setup, PROCESS_ROUNDS)]

    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        barrier = manager.Barrier(PROCESSES)
        wins = manager.list()
        processes = [
            ctx.Process(target=_process_caller, args=(path, i, keys, barrier, wins))
            for i in range(PROCESSES)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=120)
        assert [p.exitcode for p in processes] == [0] * PROCESSES
        per_round = [list(wins).count(r) for r in range(PROCESS_ROUNDS)]

    assert per_round == [rules.capacity] * PROCESS_ROUNDS


class CheckThenActStore(SQLiteCalendarStore):
    """A deliberately broken calendar: it checks for room, then writes, in two steps.

    This is the bug the real ``hold`` exists to prevent. Between the check and
    the write, other callers can make the same check and see the same room.
    """

    def hold(self, slot, call_id):
        room = {o.slot: o.free for o in self.open_slots(slot.start.date(), 1)}
        if room.get(slot, 0) <= 0:
            raise SlotTaken(slot.key)
        time.sleep(0.005)  # the conversation, compressed: time passes between check and act
        now = self.now()
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO appointments (slot_start, slot_end, status, hold_expires_at, "
                "call_id, created_at, updated_at) VALUES (?, ?, 'held', ?, ?, ?, ?)",
                (
                    slot.start.isoformat(),
                    slot.end.isoformat(),
                    (now + timedelta(minutes=5)).isoformat(),
                    call_id,
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
        return call_id


def test_the_race_is_real_check_then_act_overbooks(tmp_path, rules, clock):
    # The same contest against the broken calendar above hands out more places
    # than the window has. If this ever stops overbooking, the contest isn't
    # racing, and the tests above prove nothing.
    path = tmp_path / "calendar.db"
    setup = CheckThenActStore(path, rules, clock=clock)
    overbooked_rounds = 0
    for round_number, slot in enumerate(windows_for_rounds(setup, 10)):
        stores = [CheckThenActStore(path, rules, clock=clock) for _ in range(CALLERS)]
        results = contest(
            [partial(s.hold, slot, f"naive-{round_number}-{i}") for i, s in enumerate(stores)]
        )
        overbooked_rounds += winners(results) > rules.capacity

    assert overbooked_rounds >= 8, f"only {overbooked_rounds} of 10 rounds overbooked"
