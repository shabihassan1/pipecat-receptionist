"""Shared fixtures: booking rules, a clock tests can move, and a calendar on disk."""

from __future__ import annotations

import pytest
from support import FakeClock

from receptionist.business import BookingRules, load_business
from receptionist.calendar import SQLiteCalendarStore
from receptionist.config import DEFAULT_BUSINESS_FILE


@pytest.fixture
def rules() -> BookingRules:
    return load_business(DEFAULT_BUSINESS_FILE).booking


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def store(tmp_path, rules, clock) -> SQLiteCalendarStore:
    return SQLiteCalendarStore(tmp_path / "calendar.db", rules, clock=clock)
