"""The SQLite calendar: holds, confirmation, expiry, finding, cancelling and rescheduling.

Time is a fake clock, so a hold expires when a test says five minutes passed.
"""

import dataclasses
import sqlite3
from datetime import date

import pytest
from support import details

from receptionist.calendar import (
    AppointmentNotFound,
    HoldExpired,
    HoldNotFound,
    SlotTaken,
    SlotUnavailable,
    SQLiteCalendarStore,
)
from receptionist.calendar.codes import CODE_ALPHABET


def window(store, key="2026-12-09T08:00"):
    return store.schedule.slot_for_key(key)


def free_in(store, slot) -> int:
    for open_slot in store.open_slots(slot.start.date(), 1):
        if open_slot.slot == slot:
            return open_slot.free
    return 0


def book(store, slot, call_id, **who):
    hold = store.hold(slot, call_id)
    return store.confirm(hold.id, call_id, details(**who))


# --- Creating the database --------------------------------------------------


def test_the_database_file_and_folder_are_created_on_first_use(tmp_path, rules, clock):
    path = tmp_path / "new" / "folder" / "calendar.db"

    SQLiteCalendarStore(path, rules, clock=clock)

    assert path.exists()
    with sqlite3.connect(path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)


def test_reopening_keeps_the_bookings(tmp_path, rules, clock):
    path = tmp_path / "calendar.db"
    first = SQLiteCalendarStore(path, rules, clock=clock)
    appointment = book(first, window(first), "call-1")

    again = SQLiteCalendarStore(path, rules, clock=clock)

    assert again.find("5550142233") == [appointment]


# --- Holds -----------------------------------------------------------------


def test_a_hold_takes_a_place_until_it_expires(store, clock):
    slot = window(store)
    assert free_in(store, slot) == 2

    hold = store.hold(slot, "call-1")

    assert free_in(store, slot) == 1
    assert hold.expires_at == clock() + store.rules.hold_duration
    clock.advance(minutes=4, seconds=59)
    assert free_in(store, slot) == 1
    # No cleanup job: once the hold's time is up, the place is simply free again.
    clock.advance(seconds=1)
    assert free_in(store, slot) == 2


def test_a_full_window_refuses_the_next_hold_and_disappears_from_open_slots(store):
    slot = window(store)
    store.hold(slot, "call-1")
    store.hold(slot, "call-2")

    with pytest.raises(SlotTaken):
        store.hold(slot, "call-3")
    assert slot not in [o.slot for o in store.open_slots(slot.start.date(), 1)]


def test_a_call_holds_one_window_at_a_time(store):
    # A caller who changes their mind doesn't keep two windows from others.
    first, second = window(store), window(store, "2026-12-09T10:00")
    store.hold(first, "call-1")

    store.hold(second, "call-1")

    assert free_in(store, first) == 2
    assert free_in(store, second) == 1


def test_holding_the_same_window_again_renews_the_hold(store, clock):
    slot = window(store)
    first = store.hold(slot, "call-1")
    clock.advance(minutes=3)

    second = store.hold(slot, "call-1")

    assert second.expires_at > first.expires_at
    assert free_in(store, slot) == 1


def test_a_failed_hold_keeps_the_callers_previous_hold(store):
    full, held = window(store), window(store, "2026-12-09T10:00")
    store.hold(held, "call-1")
    store.hold(full, "call-2")
    store.hold(full, "call-3")

    with pytest.raises(SlotTaken):
        store.hold(full, "call-1")

    assert free_in(store, held) == 1


def test_release_frees_the_calls_hold_at_once(store):
    slot = window(store)
    store.hold(slot, "call-1")

    store.release("call-1")

    assert free_in(store, slot) == 2


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("2026-12-08T08:00", "too soon"),  # starts within the two-hour lead time
        ("2026-12-22T08:00", "horizon"),  # day 15
    ],
)
def test_windows_outside_the_rules_cant_be_held(store, key, reason):
    with pytest.raises(SlotUnavailable, match=reason):
        store.hold(window(store, key), "call-1")


def test_a_window_that_was_bookable_becomes_too_soon_as_time_passes(store, clock):
    slot = window(store, "2026-12-08T10:00")
    store.hold(slot, "call-1")
    clock.advance(hours=1, minutes=1)

    with pytest.raises(SlotUnavailable, match="too soon"):
        store.hold(slot, "call-2")


# --- Confirming --------------------------------------------------------------


def test_confirming_turns_the_hold_into_a_booking_with_a_code(store):
    slot = window(store)
    hold = store.hold(slot, "call-1")

    appointment = store.confirm(hold.id, "call-1", details())

    assert appointment.status == "confirmed"
    assert appointment.slot == slot
    assert appointment.details == details()
    assert len(appointment.confirmation) == 4
    assert set(appointment.confirmation) <= set(CODE_ALPHABET)
    assert free_in(store, slot) == 1


def test_an_expired_hold_cant_be_confirmed(store, clock):
    hold = store.hold(window(store), "call-1")
    clock.advance(minutes=5)

    with pytest.raises(HoldExpired):
        store.confirm(hold.id, "call-1", details())


def test_another_calls_hold_cant_be_confirmed(store):
    # Even if the LLM passed another call's hold id, it would look like no hold.
    hold = store.hold(window(store), "call-1")

    with pytest.raises(HoldNotFound):
        store.confirm(hold.id, "call-2", details())


@pytest.mark.parametrize("hold_id", [0, 999, -1])
def test_a_made_up_hold_cant_be_confirmed(store, hold_id):
    with pytest.raises(HoldNotFound):
        store.confirm(hold_id, "call-1", details())


def test_a_hold_can_be_confirmed_only_once(store):
    hold = store.hold(window(store), "call-1")
    store.confirm(hold.id, "call-1", details())

    with pytest.raises(HoldNotFound):
        store.confirm(hold.id, "call-1", details())


def test_a_released_hold_cant_be_confirmed(store):
    first = store.hold(window(store), "call-1")
    store.hold(window(store, "2026-12-09T10:00"), "call-1")

    with pytest.raises(HoldNotFound):
        store.confirm(first.id, "call-1", details())


def test_confirmation_codes_are_unique(store):
    codes = []
    for day in range(9, 22):
        for slot in store.schedule.windows_on(date(2026, 12, day)):
            for caller in range(2):
                codes.append(book(store, slot, f"call-{day}-{slot.key}-{caller}").confirmation)
    assert len(codes) == 80  # 9 weekdays of 4 windows and 2 Saturdays of 2, two visits each
    assert len(set(codes)) == len(codes)


def test_a_code_already_in_use_is_drawn_again(store, monkeypatch):
    drawn = iter(["K7PA", "K7PA", "M3TX"])
    monkeypatch.setattr("receptionist.calendar.sqlite.new_code", lambda: next(drawn))

    first = book(store, window(store), "call-1")
    second = book(store, window(store), "call-2")

    assert (first.confirmation, second.confirmation) == ("K7PA", "M3TX")


def test_the_database_itself_refuses_a_confirmed_booking_over_capacity(store):
    # Even code that skipped the checks couldn't overbook: a trigger refuses it.
    slot = window(store)
    book(store, slot, "call-1")
    book(store, slot, "call-2")

    with store._connection() as conn, pytest.raises(sqlite3.IntegrityError, match="capacity"):
        conn.execute(
            "INSERT INTO appointments (slot_start, slot_end, status, call_id, confirmation, "
            "phone, created_at, updated_at) VALUES (?, ?, 'confirmed', 'rogue', 'ZZZZ', '1', "
            "'', '')",
            (slot.start.isoformat(), slot.end.isoformat()),
        )


# --- Finding ---------------------------------------------------------------


def test_find_returns_upcoming_bookings_for_a_phone_number_in_order(store, clock):
    later = book(store, window(store, "2026-12-15T12:00"), "call-1")
    sooner = book(store, window(store, "2026-12-09T08:00"), "call-2")
    book(store, window(store, "2026-12-10T08:00"), "call-3", phone="5550199999")

    assert store.find("5550142233") == [sooner, later]
    assert store.find("5550100000") == []


def test_find_leaves_out_past_and_cancelled_bookings(store, clock):
    past = book(store, window(store, "2026-12-08T10:00"), "call-1")
    cancelled = book(store, window(store, "2026-12-09T10:00"), "call-2")
    store.cancel(cancelled.id)

    clock.advance(hours=5)  # 12:00: the 10-to-12 visit is over

    assert past not in store.find("5550142233")
    assert store.find("5550142233") == []


# --- Cancelling ---------------------------------------------------------------


def test_cancelling_frees_the_place(store):
    slot = window(store)
    appointment = book(store, slot, "call-1")

    cancelled = store.cancel(appointment.id)

    assert cancelled.status == "cancelled"
    assert free_in(store, slot) == 2


def test_an_appointment_can_be_cancelled_only_once(store):
    appointment = book(store, window(store), "call-1")
    store.cancel(appointment.id)

    with pytest.raises(AppointmentNotFound):
        store.cancel(appointment.id)


def test_a_hold_is_not_an_appointment_to_cancel(store):
    hold = store.hold(window(store), "call-1")

    with pytest.raises(AppointmentNotFound):
        store.cancel(hold.id)


# --- Rescheduling -------------------------------------------------------------


def test_rescheduling_moves_the_booking_in_one_step(store):
    old_slot, new_slot = window(store), window(store, "2026-12-10T12:00")
    appointment = book(store, old_slot, "call-1")
    hold = store.hold(new_slot, "call-2")

    moved = store.reschedule(appointment.id, hold.id, "call-2")

    assert moved.slot == new_slot
    assert moved.details == appointment.details
    assert moved.confirmation != appointment.confirmation
    assert store.find("5550142233") == [moved]
    assert free_in(store, old_slot) == 2
    assert free_in(store, new_slot) == 1


def test_a_failed_reschedule_changes_nothing(store, clock):
    # The hold expired, so confirming the new window fails, and the old
    # booking must still stand: never zero bookings, never two.
    old_slot, new_slot = window(store), window(store, "2026-12-10T12:00")
    appointment = book(store, old_slot, "call-1")
    hold = store.hold(new_slot, "call-2")
    clock.advance(minutes=6)

    with pytest.raises(HoldExpired):
        store.reschedule(appointment.id, hold.id, "call-2")

    assert store.find("5550142233") == [appointment]
    assert free_in(store, old_slot) == 1


def test_rescheduling_a_cancelled_appointment_leaves_the_hold_alone(store):
    appointment = book(store, window(store), "call-1")
    store.cancel(appointment.id)
    hold = store.hold(window(store, "2026-12-10T12:00"), "call-2")

    with pytest.raises(AppointmentNotFound):
        store.reschedule(appointment.id, hold.id, "call-2")

    assert store.find("5550142233") == []
    assert free_in(store, hold.slot) == 1


def test_a_reschedule_rolls_back_if_the_last_step_fails(store, monkeypatch):
    # Force a failure after the new window is confirmed but before the old
    # booking is cancelled. The transaction must undo the first step.
    old_slot, new_slot = window(store), window(store, "2026-12-10T12:00")
    appointment = book(store, old_slot, "call-1")
    hold = store.hold(new_slot, "call-2")
    confirm_row = store._confirm_row

    def confirm_then_crash(*args):
        confirm_row(*args)
        raise RuntimeError("power cut")

    monkeypatch.setattr(store, "_confirm_row", confirm_then_crash)

    with pytest.raises(RuntimeError):
        store.reschedule(appointment.id, hold.id, "call-2")

    monkeypatch.undo()
    assert store.find("5550142233") == [appointment]
    # The new window is still only held, so the caller can try again.
    assert store.reschedule(appointment.id, hold.id, "call-2").slot == new_slot


def test_a_visit_that_has_started_cant_be_found_to_change(store, clock):
    appointment = book(store, window(store, "2026-12-08T10:00"), "call-1")
    assert store.find("5550142233") == [appointment]

    clock.advance(hours=3, minutes=1)  # 10:01: the technician may be on the way

    assert store.find("5550142233") == []


def test_holds_over_a_lowered_capacity_are_refused_as_taken(tmp_path, rules, clock):
    # Another process opened the calendar with fewer technicians while two
    # holds were live. The trigger refuses the second confirm, as SlotTaken.
    path = tmp_path / "calendar.db"
    store = SQLiteCalendarStore(path, rules, clock=clock)
    slot = window(store)
    first, second = store.hold(slot, "call-1"), store.hold(slot, "call-2")
    SQLiteCalendarStore(path, dataclasses.replace(rules, capacity=1), clock=clock)

    store.confirm(first.id, "call-1", details())
    with pytest.raises(SlotTaken):
        store.confirm(second.id, "call-2", details())
