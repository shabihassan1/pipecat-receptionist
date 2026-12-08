"""The booking section of the business file is validated when it loads."""

from datetime import time, timedelta

import pytest
import yaml

from receptionist.business import BusinessFileError, load_business, parse_booking_rules
from receptionist.config import DEFAULT_BUSINESS_FILE

VALID = {
    "time_zone": "America/Chicago",
    "windows": {"monday": {"from": "8:00 AM", "until": "4:00 PM"}},
}


def rules(**changes):
    return parse_booking_rules({**VALID, **changes})


def test_the_bundled_business_books_two_hour_windows_for_two_technicians():
    booking = load_business(DEFAULT_BUSINESS_FILE).booking

    assert booking.time_zone.key == "America/Chicago"
    assert booking.window == timedelta(hours=2)
    assert booking.capacity == 2
    assert booking.horizon_days == 14
    assert booking.lead_time == timedelta(hours=2)
    assert booking.hold_duration == timedelta(minutes=5)
    # Monday to Saturday; Sunday is closed.
    assert sorted(booking.days) == [0, 1, 2, 3, 4, 5]
    assert booking.days[5].last_end == time(12, 0)


def test_unset_numbers_take_the_defaults():
    booking = rules()

    assert booking.capacity == 2
    assert booking.window == timedelta(hours=2)
    assert booking.hold_duration == timedelta(minutes=5)


def test_day_names_are_case_insensitive_and_closed_days_are_left_out():
    booking = rules(
        windows={"Tuesday": {"from": "9:00 AM", "until": "1:00 PM"}, "sunday": "closed"}
    )

    assert booking.days == {1: booking.days[1]}
    assert booking.days[1].first_start == time(9, 0)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"time_zone": "Mars/Olympus"}, "not a time zone"),
        ({"windows": {"funday": "closed"}}, "not a weekday"),
        ({"windows": {"monday": "closed"}}, "no open day"),
        ({"windows": {"monday": {"from": "8:00 AM"}}}, "'from' and 'until'"),
        ({"windows": {"monday": {"from": "8am", "until": "4:00 PM"}}}, "not a time"),
        # 8 to 3 is three and a half two-hour windows.
        ({"windows": {"monday": {"from": "8:00 AM", "until": "3:00 PM"}}}, "whole number"),
        ({"windows": {"monday": {"from": "4:00 PM", "until": "8:00 AM"}}}, "whole number"),
        ({"technicians_per_window": 0}, "greater than zero"),
        ({"technicians_per_window": 1.5}, "whole"),
        ({"hold_minutes": -1}, "greater than zero"),
        ({"window_hours": "two"}, "must be a number"),
        ({"window_hours": True}, "must be a number"),
    ],
)
def test_invalid_rules_are_rejected_with_a_clear_message(changes, message):
    with pytest.raises(BusinessFileError, match=message):
        rules(**changes)


def test_zero_lead_time_is_allowed():
    assert rules(lead_time_hours=0).lead_time == timedelta(0)


def test_a_business_file_without_booking_rules_is_reported(tmp_path):
    raw = yaml.safe_load(DEFAULT_BUSINESS_FILE.read_text(encoding="utf-8"))
    del raw["booking"]
    path = tmp_path / "business.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(BusinessFileError, match="booking"):
        load_business(path)
