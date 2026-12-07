import pytest

from receptionist.business import Business, load_business
from receptionist.config import DEFAULT_BUSINESS_FILE
from receptionist.prompts import build_system_prompt


@pytest.fixture(scope="module")
def business() -> Business:
    return load_business(DEFAULT_BUSINESS_FILE)


@pytest.fixture(scope="module")
def prompt(business) -> str:
    return build_system_prompt(business)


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
    assert "call them back" in lowered
    assert "never offer to" in lowered


def test_prompt_never_offers_to_schedule(prompt):
    # The bot can't book yet, and the fallback model kept asking
    # "Would you like to schedule a visit?" without this rule.
    assert "never ask whether the caller wants to schedule" in prompt.lower()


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
