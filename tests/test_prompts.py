from datetime import UTC, datetime

import pytest

from receptionist.business import Business, load_business
from receptionist.config import DEFAULT_BUSINESS_FILE
from receptionist.prompts import build_system_prompt, describe_booking

# 13:05 UTC is 7:05 AM in Chicago, on Tuesday 8 December 2026.
NOW = datetime(2026, 12, 8, 13, 5, tzinfo=UTC)


@pytest.fixture(scope="module")
def business() -> Business:
    return load_business(DEFAULT_BUSINESS_FILE)


@pytest.fixture(scope="module")
def prompt(business) -> str:
    return build_system_prompt(business, NOW)


def test_prompt_names_the_business_and_receptionist(prompt, business):
    assert business.name in prompt
    assert business.receptionist_name in prompt


def test_prompt_contains_every_fact(prompt, business):
    assert business.phone in prompt
    assert business.address in prompt
    for hours in business.hours:
        assert hours.describe() in prompt
    for town in business.service_area.towns:
        assert town in prompt
    for service in business.services:
        assert f"{service.name}: {service.price}" in prompt
    for note in business.pricing_notes:
        assert note in prompt
    assert business.emergency.surcharge in prompt


def test_prompt_is_written_for_voice(prompt):
    lowered = prompt.lower()
    assert "no markdown" in lowered
    assert "never invent prices" in lowered
    assert "call back" in lowered


def test_prompt_states_the_date_and_time_zone_so_tomorrow_works(prompt):
    assert "it is Tuesday, December 8, 2026, 7:05 AM where the business is" in prompt
    assert "(America/Chicago)" in prompt
    assert "YYYY-MM-DD" in prompt


def test_prompt_never_lets_the_model_claim_a_booking_on_its_own(prompt):
    lowered = " ".join(prompt.lower().split())
    assert "never say a visit is booked, moved or cancelled unless a tool result says so" in lowered
    assert "never make up a time" in lowered
    assert "read a phone number back only once a tool has accepted all of it" in lowered
    assert "don't ask the caller anything in that same reply" in lowered
    assert "spell confirmation codes" in lowered
    assert "never guess or offer one" in lowered
    assert "call transfer_to_human" in lowered
    assert "connects them to the on-call team" in lowered


def test_prompt_describes_the_booking_rules(prompt, business):
    assert describe_booking(business.booking) in prompt
    assert describe_booking(business.booking).startswith(
        "visits are booked in 2-hour arrival windows: Monday 8 AM to 4 PM;"
    )
    assert "Saturday 8 AM to 12 PM" in prompt


def test_prompt_has_no_markdown_of_its_own(prompt):
    # The prompt models the style it asks for: no headings, bold or tables.
    assert "#" not in prompt
    assert "**" not in prompt
    assert "|" not in prompt


def test_prompt_asks_for_short_direct_replies(prompt):
    # Long replies were the main cost on the first live call: one three-sentence
    # answer took 11 seconds to speak.
    lowered = prompt.lower()
    assert "one or two short sentences" in lowered
    assert "thirty words at most" in lowered
    assert "answer only what was asked" in lowered
    assert "no filler" in lowered
    assert "at most one, at the end" in lowered


def test_prompt_asks_to_repeat_rather_than_guess(prompt):
    assert "ask them to repeat it instead of guessing" in prompt.lower()
