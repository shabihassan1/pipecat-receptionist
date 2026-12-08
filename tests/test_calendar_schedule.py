"""Which windows exist and which can be booked: pure date arithmetic, no database."""

from datetime import date, timedelta

import pytest
from support import START, FakeClock, local

from receptionist.calendar import Schedule, SlotUnavailable


@pytest.fixture
def schedule(rules) -> Schedule:
    return Schedule(rules)


def test_a_weekday_has_four_two_hour_windows(schedule):
    windows = schedule.windows_on(date(2026, 12, 9))  # Wednesday

    assert [w.start.hour for w in windows] == [8, 10, 12, 14]
    assert all(w.end - w.start == timedelta(hours=2) for w in windows)
    assert windows[0].start == local(9, 8)


def test_saturday_is_shorter_and_sunday_is_closed(schedule):
    assert [w.start.hour for w in schedule.windows_on(date(2026, 12, 12))] == [8, 10]
    assert schedule.windows_on(date(2026, 12, 13)) == []


def test_window_ids_round_trip(schedule):
    slot = schedule.windows_on(date(2026, 12, 9))[1]

    assert slot.key == "2026-12-09T10:00"
    assert schedule.slot_for_key("2026-12-09T10:00") == slot


@pytest.mark.parametrize(
    "key",
    [
        "2026-12-09T09:00",
        "2026-12-13T08:00",
        "2026-12-09T16:00",
        "next tuesday",
        "",
        "2026-13-01T08:00",
    ],
)
def test_made_up_window_ids_are_rejected(schedule, key):
    # 9:00 isn't a window start, Sunday is closed, 4 PM is after the last window.
    with pytest.raises(SlotUnavailable):
        schedule.slot_for_key(key)


def test_lead_time_hides_windows_starting_too_soon(schedule):
    # At 7:00 with a two-hour lead, the 8-to-10 window is too soon; 10 is the first.
    now = FakeClock()()
    today = schedule.bookable_windows(START.date(), 1, now)

    assert [w.start.hour for w in today] == [10, 12, 14]
    with pytest.raises(SlotUnavailable, match="too soon"):
        schedule.check_bookable(schedule.slot_for_key("2026-12-08T08:00"), now)
    schedule.check_bookable(schedule.slot_for_key("2026-12-08T10:00"), now)


def test_the_horizon_counts_today_as_day_one(schedule):
    now = FakeClock()()
    windows = schedule.bookable_windows(START.date(), 30, now)

    # 14 days: Tuesday 8 December to Monday 21 December.
    assert windows[-1].start.date() == date(2026, 12, 21)
    schedule.check_bookable(schedule.slot_for_key("2026-12-21T14:00"), now)
    with pytest.raises(SlotUnavailable, match="horizon"):
        schedule.check_bookable(schedule.slot_for_key("2026-12-22T08:00"), now)


def test_days_in_the_past_are_skipped(schedule):
    now = FakeClock()()
    windows = schedule.bookable_windows(date(2026, 12, 1), 8, now)

    assert windows[0].start == local(8, 10)
