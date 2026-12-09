import pytest

from receptionist.business import (
    BusinessFileError,
    SilenceRules,
    load_business,
    parse_call_handling,
)
from receptionist.config import DEFAULT_BUSINESS_FILE


def test_loads_the_bundled_business():
    business = load_business(DEFAULT_BUSINESS_FILE)

    assert business.name == "Northside Plumbing"
    assert business.greeting.startswith("Thanks for calling Northside Plumbing")
    assert {h.days for h in business.hours} == {"Monday to Friday", "Saturday", "Sunday"}
    assert "Brookfield" in business.service_area.towns
    assert business.services
    assert all(s.price for s in business.services)
    assert business.emergency.available


def test_closed_days_describe_as_closed():
    business = load_business(DEFAULT_BUSINESS_FILE)
    sunday = next(h for h in business.hours if h.days == "Sunday")

    assert sunday.describe() == "Sunday: closed"


def test_missing_field_is_reported(tmp_path):
    path = tmp_path / "business.yaml"
    path.write_text("name: Incomplete Co\n", encoding="utf-8")

    with pytest.raises(BusinessFileError, match="receptionist_name"):
        load_business(path)


def test_non_mapping_is_rejected(tmp_path):
    path = tmp_path / "business.yaml"
    path.write_text("- just\n- a list\n", encoding="utf-8")

    with pytest.raises(BusinessFileError, match="mapping"):
        load_business(path)


def test_call_handling_comes_from_the_business_file():
    calls = load_business(DEFAULT_BUSINESS_FILE).calls

    assert calls.silence.ask_after_secs == 8
    assert calls.silence.times == 2
    assert calls.silence.still_there == "Are you still there?"
    # Folded YAML text is joined into one line to speak.
    assert "\n" not in calls.silence.goodbye
    assert calls.transfer.number == "(555) 010-4499"
    assert calls.transfer.hold_message.startswith("Please hold")
    assert calls.transfer.after_failed_turns == 2
    assert calls.code_attempts == 3
    assert calls.detail_pause_secs == 1.5


def test_call_handling_defaults_fill_in_what_is_left_out():
    calls = parse_call_handling({"transfer": {"number": "555 010 4499"}})

    assert calls.silence == SilenceRules()
    assert calls.transfer.hold_message == "Please hold while I connect you to our on-call team."
    assert calls.code_attempts == 3


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({}, "transfer needs a number"),
        ({"transfer": {"number": " "}}, "transfer needs a number"),
        ({"transfer": {"number": "1"}, "silence": {"ask_after_secs": 1}}, "at least 2"),
        ({"transfer": {"number": "1"}, "silence": {"ask_after_secs": "soon"}}, "a number"),
        ({"transfer": {"number": "1"}, "silence": {"times": 1.5}}, "whole number"),
        ({"transfer": {"number": "1"}, "silence": {"still_there": ""}}, "words to say"),
        ({"transfer": {"number": "1"}, "code_attempts": 0}, "at least 1"),
        ({"transfer": {"number": "1"}, "detail_pause_secs": 9}, "4 or less"),
        ({"transfer": {"number": "1"}, "detail_pause_secs": True}, "a number"),
        ("off", "must be a mapping"),
    ],
)
def test_call_handling_mistakes_are_reported(raw, message):
    with pytest.raises(BusinessFileError, match=message):
        parse_call_handling(raw)


def test_silence_can_be_turned_off():
    calls = parse_call_handling({"transfer": {"number": "1"}, "silence": {"ask_after_secs": 0}})

    assert calls.silence.ask_after_secs == 0
