"""The tool handlers never trust the model's arguments.

Handlers are called directly, as Flows would call them, with the arguments a
confused or manipulated model might send.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from support import details

from receptionist.booking.flow import BookingFlow
from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar
from receptionist.config import DEFAULT_BUSINESS_FILE

CONTACT = {"name": "Dana Whitfield", "phone": "555-014-2233", "address": "12 Alder Way"}


@pytest.fixture
def flow(store) -> BookingFlow:
    return BookingFlow(load_business(DEFAULT_BUSINESS_FILE), AsyncCalendar(store), "call-1")


class FakeFlowManager(SimpleNamespace):
    """Just enough of a FlowManager: its state, and the context the caller's words are in."""

    def __init__(self) -> None:
        super().__init__(state={}, said=[])

    def hears(self, *lines: str) -> None:
        self.said.extend(lines)

    def get_current_context(self) -> list[dict]:
        return [{"role": "user", "content": line} for line in self.said]


@pytest.fixture
def fm() -> FakeFlowManager:
    fm = FakeFlowManager()
    # Most tests are about other things: the caller has said their number.
    fm.hears("My number is 555 014 2233.")
    return fm


def node_name(node) -> str | None:
    return node["name"] if node else None


async def ready_to_hold(flow, fm):
    await flow.start_booking({"issue": "leaky tap"}, fm)
    result, node = await flow.record_contact_details(CONTACT, fm)
    assert node_name(node) == "offer_slots", result


# --- Contact details -----------------------------------------------------------


@pytest.mark.parametrize("phone", ["555-0142", "555 014 22334 5", "call me", ""])
async def test_a_phone_number_without_ten_digits_is_refused(flow, fm, phone):
    result, node = await flow.record_contact_details({**CONTACT, "phone": phone}, fm)

    assert "error" in result
    assert node is None
    assert "phone" not in fm.state.get("booking", {})


@pytest.mark.parametrize(
    ("spoken", "digits"),
    [
        ("(555) 014-2233", "5550142233"),
        ("+1 555 014 2233", "5550142233"),
        ("five five five, oh one four, two two three three", "5550142233"),
    ],
)
async def test_phone_numbers_are_normalized_and_read_back_digit_by_digit(flow, fm, spoken, digits):
    fm.hears(spoken)
    result, _ = await flow.record_contact_details({**CONTACT, "phone": spoken}, fm)

    assert fm.state["booking"]["phone"] == digits
    assert result["phone_digits"] == "5 5 5, 0 1 4, 2 2 3 3"


async def test_a_phone_number_the_caller_never_said_is_refused(flow):
    # Seen live: given only a name, the model filled in the business's own
    # number and address from its prompt.
    fm = FakeFlowManager()
    fm.hears("Dana Whitfield.")
    invented = {"name": "Dana Whitfield", "phone": "555-010-4477", "address": "2140 Larch Street"}

    result, node = await flow.record_contact_details(invented, fm)

    assert node is None
    assert "business's own number" in result["error"]
    assert "business's own address" in result["error"]
    assert "phone" not in fm.state.get("booking", {})


async def test_a_number_said_over_several_turns_counts_as_said(flow):
    fm = FakeFlowManager()
    fm.hears("It's five five five,", "zero one four,", "two two three three.")

    _, node = await flow.record_contact_details(CONTACT, fm)

    assert node_name(node) == "offer_slots"


async def test_the_business_number_is_refused_even_if_the_caller_says_it(flow):
    fm = FakeFlowManager()
    fm.hears("Is this 555 010 4477?")

    result, _ = await flow.record_contact_details({**CONTACT, "phone": "5550104477"}, fm)

    assert "business's own number" in result["error"]


async def test_missing_contact_details_are_named(flow, fm):
    result, node = await flow.record_contact_details({"name": "Dana"}, fm)

    assert node is None
    assert "address is missing" in result["error"]
    assert "phone is missing" in result["error"]


async def test_braces_in_caller_text_cant_reach_the_prompt_templates(flow, fm):
    # Flows fills {{ key }} placeholders in node prompts from its state.
    await flow.record_contact_details({**CONTACT, "name": "{{ booking.phone }} Dana"}, fm)

    assert fm.state["booking"]["name"] == "booking.phone  Dana"


# --- Availability -------------------------------------------------------------


@pytest.mark.parametrize(
    ("date", "message"),
    [("next tuesday", "not a date"), ("2026-12-01", "has passed"), ("2026-02-30", "not a date")],
)
async def test_bad_dates_are_explained_not_guessed(flow, fm, date, message):
    result, node = await flow.check_availability({"date": date}, fm)

    assert message in result["error"]
    assert node is None


async def test_a_date_past_the_horizon_says_how_far_ahead_booking_goes(flow, fm):
    result, _ = await flow.check_availability({"date": "2027-01-15"}, fm)

    assert result["options"] == []
    assert "Monday the 21st" in result["note"]


async def test_at_most_three_options_and_mornings_only_when_asked(flow, fm):
    result, _ = await flow.check_availability({"part_of_day": "morning"}, fm)

    assert len(result["options"]) == 3
    assert all(int(o["slot_id"][11:13]) < 12 for o in result["options"])


async def test_an_unknown_part_of_day_is_ignored(flow, fm):
    result, _ = await flow.check_availability({"part_of_day": "midnight"}, fm)

    # 7 AM today: 10 to noon is the first window outside the lead time.
    assert result["options"][0]["slot_id"] == "2026-12-08T10:00"


async def test_a_full_day_points_to_the_next_openings(flow, fm, store):
    day = store.schedule.slot_for_key("2026-12-09T08:00").start.date()
    for slot in store.schedule.windows_on(day):
        for caller in range(2):
            hold = store.hold(slot, f"other-{slot.key}-{caller}")
            store.confirm(hold.id, hold.call_id, details(phone="5550199999"))

    result, _ = await flow.check_availability({"date": "2026-12-09"}, fm)

    assert "Nothing is open" in result["note"]
    assert result["options"][0]["slot_id"] == "2026-12-10T08:00"


# --- Holding and confirming ---------------------------------------------------


@pytest.mark.parametrize("slot_id", ["2026-12-09T09:00", "2026-12-13T08:00", "tomorrow", ""])
async def test_a_made_up_window_is_refused(flow, fm, store, slot_id):
    await ready_to_hold(flow, fm)

    result, node = await flow.hold_slot({"slot_id": slot_id}, fm)

    assert "error" in result
    assert node is None
    assert "hold" not in fm.state


async def test_a_window_cant_be_held_before_the_contact_details(flow, fm):
    await flow.start_booking({}, fm)

    result, node = await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    assert "error" in result
    assert node_name(node) == "booking_contact"


async def test_the_hold_id_stays_out_of_the_models_hands(flow, fm):
    await ready_to_hold(flow, fm)

    result, node = await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    assert node_name(node) == "read_back"
    assert "id" not in result and "hold_id" not in result
    assert fm.state["hold"]["slot_id"] == "2026-12-09T08:00"


async def test_the_read_back_contains_every_detail_to_check(flow, fm):
    await ready_to_hold(flow, fm)

    _, node = await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    # Spoken in fixed words on entering the read-back, not left to the model.
    assert node["respond_immediately"] is False
    [read_back] = node["pre_actions"]
    assert read_back["type"] == "tts_say"
    for detail in ("Dana Whitfield", "5 5 5, 0 1 4, 2 2 3 3", "12 Alder Way", "leaky tap"):
        assert detail in read_back["text"]
    assert "tomorrow, Wednesday the 9th, between 8 and 10 in the morning" in read_back["text"]


async def test_the_code_is_spoken_by_code_spelled_with_the_phonetic_alphabet(flow, fm, monkeypatch):
    monkeypatch.setattr("receptionist.calendar.sqlite.new_code", lambda: "DNKE")
    await ready_to_hold(flow, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    result, node = await flow.confirm_booking({}, fm)

    spelled = "D as in delta, N as in november, K as in kilo, E as in echo"
    assert result["say_code"] == spelled
    # The confirmation is spoken as fixed text on entering wrap-up, not left to the LLM.
    [announce] = node["pre_actions"]
    assert announce["type"] == "tts_say"
    assert f"Your confirmation code is {spelled}." in announce["text"]
    assert node["respond_immediately"] is False


async def test_a_lapsed_hold_is_taken_again_if_the_window_is_still_free(flow, fm, store, clock):
    await ready_to_hold(flow, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)
    clock.advance(minutes=10)

    result, node = await flow.confirm_booking({}, fm)

    assert result["status"] == "booked"
    assert node_name(node) == "wrap_up"
    assert len(store.find("5550142233")) == 1


async def test_a_lapsed_hold_on_a_window_taken_meanwhile_goes_back_to_the_offer(
    flow, fm, store, clock
):
    await ready_to_hold(flow, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)
    clock.advance(minutes=10)
    slot = store.schedule.slot_for_key("2026-12-09T08:00")
    for caller in ("other-1", "other-2"):
        store.hold(slot, caller)

    result, node = await flow.confirm_booking({}, fm)

    assert result["status"] == "window gone"
    assert node_name(node) == "offer_slots"
    assert store.find("5550142233") == []


async def test_corrected_details_are_validated_and_read_back_again(flow, fm):
    await ready_to_hold(flow, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    bad, node = await flow.correct_details({"phone": "123"}, fm)
    assert "error" in bad and node is None

    _, node = await flow.correct_details({"address": "14 Alder Way"}, fm)
    assert node_name(node) == "read_back"
    assert "14 Alder Way" in node["pre_actions"][0]["text"]


# --- Existing bookings ----------------------------------------------------------


async def book_two(store):
    codes = []
    for key in ("2026-12-09T08:00", "2026-12-10T08:00"):
        hold = store.hold(store.schedule.slot_for_key(key), f"earlier-{key}")
        codes.append(store.confirm(hold.id, hold.call_id, details()).confirmation)
    return codes


async def test_only_bookings_this_call_looked_up_can_be_cancelled(flow, fm, store):
    codes = await book_two(store)
    hold = store.hold(store.schedule.slot_for_key("2026-12-11T08:00"), "stranger")
    strangers = store.confirm(hold.id, "stranger", details(phone="5550199999")).confirmation
    await flow.find_booking({"phone": "5550142233"}, fm)

    result, node = await flow.start_cancellation({"confirmation_code": strangers}, fm)

    assert "error" in result and node is None
    result, node = await flow.start_cancellation({"confirmation_code": codes[1]}, fm)
    assert node_name(node) == "confirm_cancellation"
    assert fm.state["selected"] == codes[1]
    assert node["pre_actions"][0]["text"] == (
        "Just to confirm, you'd like to cancel your visit Thursday the 10th, between 8 and 10 "
        "in the morning?"
    )


async def test_several_visits_found_are_read_out_and_the_caller_asked_which(flow, fm, store):
    await book_two(store)

    _, node = await flow.find_booking({"phone": "5550142233"}, fm)

    said = node["pre_actions"][0]["text"]
    assert said.startswith("I found 2 visits under that number: tomorrow, Wednesday the 9th")
    assert said.endswith("Which one is it?")


async def test_with_one_booking_found_a_garbled_code_still_means_that_one(flow, fm, store):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    code = store.confirm(hold.id, "earlier", details()).confirmation
    await flow.find_booking({"phone": "5550142233"}, fm)

    _, node = await flow.start_reschedule({"confirmation_code": "kilo seven"}, fm)

    assert node_name(node) == "offer_slots"
    assert fm.state["selected"] == code


async def test_finding_nothing_reads_the_searched_number_back(flow, fm):
    fm.hears("It's 555 010 9999.")
    result, node = await flow.find_booking({"phone": "555 010 9999"}, fm)

    assert result == {"found": 0, "searched": "5 5 5, 0 1 0, 9 9 9 9"}
    assert node is None


async def test_rescheduling_never_offers_the_current_window(flow, fm, store):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    store.confirm(hold.id, "earlier", details())
    await flow.find_booking({"phone": "5550142233"}, fm)
    await flow.start_reschedule({"confirmation_code": ""}, fm)

    result, _ = await flow.check_availability({"date": "2026-12-09"}, fm)

    assert "2026-12-09T08:00" not in [o["slot_id"] for o in result["options"]]


async def test_find_booking_only_searches_a_number_the_caller_said(flow, fm):
    result, node = await flow.find_booking({"phone": "555 019 9999"}, fm)

    assert "hasn't said" in result["error"]
    assert node is None


async def test_a_callback_needs_a_name_and_a_real_number(flow, fm):
    result, node = await flow.record_callback({"name": "Dana", "phone": "12"}, fm)

    assert "error" in result and node is None
    result, node = await flow.record_callback_urgent({"name": "Dana", "phone": "5550142233"}, fm)
    assert node_name(node) == "wrap_up"
    assert "right back" in node["task_messages"][0]["content"]


# --- Duplicate calls and other edge cases ---------------------------------------


async def test_the_same_confirm_sent_twice_at_once_books_once(flow, fm, store):
    # Models sometimes repeat a call in one response, and Pipecat runs the
    # calls of a response in parallel.
    await ready_to_hold(flow, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    first, second = await asyncio.gather(flow.confirm_booking({}, fm), flow.confirm_booking({}, fm))

    assert first == second
    assert first[0]["status"] == "booked"
    assert len(store.find("5550142233")) == 1


async def test_the_same_move_sent_twice_at_once_moves_once_and_says_so(flow, fm, store):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    store.confirm(hold.id, "earlier", details())
    await flow.find_booking({"phone": "5550142233"}, fm)
    await flow.start_reschedule({"confirmation_code": ""}, fm)
    await flow.hold_slot({"slot_id": "2026-12-10T08:00"}, fm)

    first, second = await asyncio.gather(
        flow.confirm_reschedule({}, fm), flow.confirm_reschedule({}, fm)
    )

    # Before the fix, the second call found the old visit gone and told the
    # caller "nothing was moved".
    assert first[0]["status"] == second[0]["status"] == "moved"
    assert [a.slot.key for a in store.find("5550142233")] == ["2026-12-10T08:00"]


@pytest.mark.parametrize(
    ("address", "refused"),
    [
        ("2140 Larch Street, Unit 3, Brookfield", True),
        ("2140 larch st", True),
        ("2140 Larch Street, Elm Grove", False),  # the same street in another town
        ("12140 Larch Street, Brookfield", False),
        ("12 Alder Way", False),
    ],
)
async def test_only_the_business_address_itself_is_refused(flow, fm, address, refused):
    result, _ = await flow.record_contact_details({**CONTACT, "address": address}, fm)

    assert ("business's own address" in result.get("error", "")) is refused


async def test_caller_text_is_capped_before_it_reaches_later_prompts(flow, fm):
    await flow.record_contact_details({**CONTACT, "name": "Dana " + "x" * 300}, fm)

    assert len(fm.state["booking"]["name"]) == 60
