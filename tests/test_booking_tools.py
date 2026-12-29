"""The tool handlers never trust the model's arguments.

Handlers are called directly, as Flows would call them, with the arguments a
confused or manipulated model might send.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pipecat.flows import NO_RESPONSE
from support import details

from receptionist.booking.flow import NO_CODE, NO_MORE_TRIES, BookingFlow
from receptionist.booking.speech import spell_code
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
    # Most tests are about other things: the caller has said their number
    # and address.
    fm.hears("My number is 555 014 2233.", "It's 12 Alder Way.")
    return fm


def node_name(node) -> str | None:
    return node["name"] if node else None


async def ready_to_hold(flow, fm):
    await flow.start_booking({"issue": "leaky tap"}, fm)
    result, node = await flow.record_contact_details(CONTACT, fm)
    assert node_name(node) == "offer_slots", result


# --- Contact details -----------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "passed", "saved"),
    [
        ("12 Alder Way, in Brookfield", "12 Alder Way", "12 Alder Way, Brookfield"),
        ("12 Alder Way, in Brookfield", "12 Alder Way, Brookfield", "12 Alder Way, Brookfield"),
        ("12 Alder Way", "12 Alder Way", "12 Alder Way"),
        # Two towns: which one it is in is for the model to say.
        ("12 Alder Way, between Millbrook and Westhaven", "12 Alder Way", "12 Alder Way"),
    ],
)
async def test_the_town_the_caller_named_stays_with_the_address(flow, said, passed, saved):
    fm = FakeFlowManager()
    fm.hears(said)

    await flow.record_contact_details({"address": passed}, fm)

    assert fm.state["booking"]["address"] == saved


async def test_a_day_the_caller_named_is_used_when_the_model_forgets_it(flow, fm):
    # Seen in a simulated call: asked for tomorrow morning, it offered today.
    fm.hears("Can someone come tomorrow morning?")
    await ready_to_hold(flow, fm)

    first, _ = await flow.check_availability({"part_of_day": "morning"}, fm)
    again, _ = await flow.check_availability({}, fm)

    assert all("tomorrow" in o["say"] for o in first["options"])
    # Asked again without a day, the model means the earliest.
    assert "tomorrow" not in again["options"][0]["say"]


async def test_an_address_the_caller_never_said_is_refused(flow, fm):
    result, node = await flow.record_contact_details({**CONTACT, "address": "9 Birch Road"}, fm)

    assert node is None
    assert "hasn't said that address" in result["error"]
    # Written differently from how the caller said it still counts.
    result, node = await flow.record_contact_details(
        {**CONTACT, "address": "12 Alder Way, Elm Grove"}, fm
    )
    assert node_name(node) == "offer_slots"


@pytest.mark.parametrize("phone", ["555 014 22334 5", "call me"])
async def test_a_phone_number_that_cant_be_one_is_refused(flow, fm, phone):
    result, node = await flow.record_contact_details({**CONTACT, "phone": phone}, fm)

    assert "error" in result
    assert node is None
    assert "phone" not in fm.state.get("booking", {})


async def test_part_of_a_number_is_kept_until_the_rest_comes(flow):
    # Seen live: the number came over several turns, and the model read back
    # "555-666-111-?" and asked for "one more digit".
    fm = FakeFlowManager()
    fm.hears("12 Alder Way", "It's five five five,", "six six six, one one one", "one.")

    result, node = await flow.record_contact_details({**CONTACT, "phone": "555 666 111"}, fm)

    assert node is NO_RESPONSE or node is None
    assert result["still_needed"] == ["phone"]
    assert result["phone"].startswith("incomplete: 9 digits so far. Don't read it back")
    assert "phone" not in fm.state["booking"]
    assert flow.failed_turns == 0

    # The model passes only the new digit: it joins what was kept.
    result, node = await flow.record_contact_details({"phone": "1"}, fm)

    assert node_name(node) == "offer_slots"
    assert fm.state["booking"]["phone"] == "5556661111"
    assert result["phone_digits"] == "5 5 5, 6 6 6, 1 1 1 1"


async def test_part_of_a_number_the_caller_never_said_is_not_kept(flow):
    # Seen in a simulated call: the model asked for the number, answered itself
    # with seven digits, and the caller's real ones could never complete them.
    fm = FakeFlowManager()
    fm.hears("Dana Miller, 12 Alder Way.")

    result, _ = await flow.record_contact_details({**CONTACT, "phone": "5550199"}, fm)

    assert result["still_needed"] == ["phone"]
    assert "phone" not in result  # no "7 digits so far"
    assert "phone_so_far" not in fm.state

    fm.hears("555 014 2233")
    _, node = await flow.record_contact_details({"phone": "555 014 2233"}, fm)

    assert node_name(node) == "offer_slots"


async def test_the_whole_number_after_part_of_it_also_works(flow):
    fm = FakeFlowManager()
    fm.hears("12 Alder Way", "It's five five five,", "zero one four two two three three.")
    await flow.record_contact_details({"phone": "555"}, fm)

    _, node = await flow.record_contact_details({**CONTACT, "phone": "555 014 2233"}, fm)

    assert node_name(node) == "offer_slots"
    assert "phone_so_far" not in fm.state


async def test_a_repeated_group_is_joined_on_the_overlap(flow):
    fm = FakeFlowManager()
    fm.hears("It's 555 014,", "014 2233.", "12 Alder Way")
    await flow.record_contact_details({"phone": "555 014"}, fm)

    _, node = await flow.record_contact_details({**CONTACT, "phone": "014 2233"}, fm)

    assert node_name(node) == "offer_slots"
    assert fm.state["booking"]["phone"] == "5550142233"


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


@pytest.mark.parametrize("passed", ["55501422333", "555014223", "555 014 2234"])
async def test_the_number_the_caller_just_said_beats_what_the_model_passed(flow, passed):
    # Seen live: a model added a digit, and the caller was asked for a number
    # they had already given in full.
    fm = FakeFlowManager()
    fm.hears("Dana Miller, 12 Alder Way.")
    said = {"role": "user", "content": "5 5 5 0 1 4 two two three three"}
    context = [
        *fm.get_current_context(),
        {"role": "assistant", "content": "What is the best phone number to reach you?"},
        said,
        {"role": "assistant", "tool_calls": [{"function": {"name": "record_contact_details"}}]},
    ]
    fm.get_current_context = lambda: context

    _, node = await flow.record_contact_details({**CONTACT, "phone": passed}, fm)

    assert node_name(node) == "offer_slots"
    assert fm.state["booking"]["phone"] == "5550142233"


async def test_a_number_said_over_several_turns_counts_as_said(flow):
    fm = FakeFlowManager()
    fm.hears("It's five five five,", "zero one four,", "two two three three.", "12 Alder Way")

    _, node = await flow.record_contact_details(CONTACT, fm)

    assert node_name(node) == "offer_slots"


async def test_the_business_number_is_refused_even_if_the_caller_says_it(flow):
    fm = FakeFlowManager()
    fm.hears("Is this 555 010 4477?")

    result, _ = await flow.record_contact_details({**CONTACT, "phone": "5550104477"}, fm)

    assert "business's own number" in result["error"]


async def test_details_are_saved_one_at_a_time(flow, fm):
    # A missing detail is "still needed", not an error, so the model can save
    # each detail as the caller gives it and ask for the next one once.
    result, node = await flow.record_contact_details({"name": "Dana", "phone": ""}, fm)
    assert result == {
        "status": "saved",
        "still_needed": ["phone", "address"],
        "ask_next": "their phone number",
        "for_example": "Thanks, Dana. What's the best number to reach you?",
    }
    assert node is None  # the model didn't speak in this reply, so it answers the result

    flow.model_spoke = True
    result, node = await flow.record_contact_details({"phone": "555 014 2233"}, fm)
    assert result["still_needed"] == ["address"]
    assert result["ask_next"] == "the address of the visit"
    # It already asked its next question in the same reply: no second one.
    assert node is NO_RESPONSE

    _, node = await flow.record_contact_details({"address": "12 Alder Way"}, fm)
    assert node_name(node) == "offer_slots"
    assert fm.state["booking"]["name"] == "Dana"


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


async def found_one(flow, fm, store) -> str:
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    code = store.confirm(hold.id, "earlier", details()).confirmation
    await flow.find_booking({"phone": "5550142233"}, fm)
    return code


async def test_finding_a_visit_asks_for_its_code_and_tells_nothing_else(flow, fm, store):
    code = await found_one(flow, fm, store)

    node = flow.verify_node()

    said = node["pre_actions"][0]["text"]
    assert said.startswith("I found a visit booked under that number. To make changes, I need")
    assert "Wednesday" not in said and "Dana" not in said
    # Neither the fixed words nor the model's instructions carry the code.
    assert code not in said and code not in node["task_messages"][0]["content"]
    assert [f.name for f in node["functions"]] == ["verify_code", "no_code"]


async def test_the_right_code_unlocks_the_visit(flow, fm, store):
    code = await found_one(flow, fm, store)

    result, node = await flow.verify_code({"code": code.lower()}, fm)

    assert result == {"status": "verified"}
    assert node_name(node) == "existing_booking"
    assert node["pre_actions"][0]["text"] == (
        "Thanks, that matches. Your visit is tomorrow, Wednesday the 9th, between 8 and 10 in "
        "the morning, for Dana Whitfield. Would you like to move it, or cancel it?"
    )
    assert code not in node["task_messages"][0]["content"]


async def test_the_code_can_be_said_with_the_phonetic_alphabet(flow, fm, store):
    code = await found_one(flow, fm, store)

    _, node = await flow.verify_code({"code": f"my code is {spell_code(code)}"}, fm)

    assert node_name(node) == "existing_booking"


async def test_a_wrong_code_is_read_back_and_counted(flow, fm, store):
    await found_one(flow, fm, store)

    result, node = await flow.verify_code({"code": "kilo seven papa three"}, fm)

    assert node is None
    assert result["error"].startswith("The code K as in kilo, 7, P as in papa, 3 doesn't match.")
    assert "2 tries left" in result["error"]


async def test_three_wrong_codes_lead_to_a_message_not_a_change(flow, fm, store):
    code = await found_one(flow, fm, store)
    for left in ("2 tries", "1 try"):
        result, _ = await flow.verify_code({"code": "K7P3"}, fm)
        assert f"{left} left" in result["error"]

    result, node = await flow.verify_code({"code": "K7P4"}, fm)

    assert result == {"status": "not verified"}
    assert node_name(node) == "take_message"
    assert node["pre_actions"][0]["text"] == NO_MORE_TRIES
    # The right code doesn't help now, and a new search doesn't give more tries.
    _, node = await flow.verify_code({"code": code}, fm)
    assert node_name(node) == "take_message"
    _, node = await flow.manage_booking({}, fm)
    assert node_name(node) == "take_message"
    assert len(store.find("5550142233")) == 1


async def test_no_code_means_a_message_instead(flow, fm, store):
    await found_one(flow, fm, store)

    result, node = await flow.no_code({}, fm)
    assert result == {"status": "taking a message"}

    assert node_name(node) == "take_message"
    assert node["pre_actions"][0]["text"] == NO_CODE
    assert [f.name for f in node["functions"]] == ["record_callback"]


async def test_a_visit_cant_be_changed_before_its_code_is_checked(flow, fm, store):
    await found_one(flow, fm, store)

    for start in (flow.start_cancellation, flow.start_reschedule):
        result, node = await start({}, fm)
        assert "hasn't been checked" in result["error"]
        assert node_name(node) == "verify_code"


async def test_only_codes_of_visits_this_call_looked_up_count(flow, fm, store):
    codes = await book_two(store)
    hold = store.hold(store.schedule.slot_for_key("2026-12-11T08:00"), "stranger")
    strangers = store.confirm(hold.id, "stranger", details(phone="5550199999")).confirmation
    await flow.find_booking({"phone": "5550142233"}, fm)

    result, node = await flow.verify_code({"code": strangers}, fm)
    assert "doesn't match" in result["error"] and node is None

    # With two visits found, the code also says which one the caller means.
    _, node = await flow.verify_code({"code": codes[1]}, fm)
    assert fm.state["selected"] == codes[1]
    _, node = await flow.start_cancellation({}, fm)
    assert node["pre_actions"][0]["text"] == (
        "Just to confirm, you'd like to cancel your visit Thursday the 10th, between 8 and 10 "
        "in the morning?"
    )


async def test_several_visits_found_are_counted_not_read_out(flow, fm, store):
    await book_two(store)

    _, node = await flow.find_booking({"phone": "5550142233"}, fm)

    said = node["pre_actions"][0]["text"]
    assert said.startswith("I found 2 visits booked under that number.")
    assert "Wednesday" not in said


async def test_finding_nothing_reads_the_searched_number_back(flow, fm):
    fm.hears("It's 555 010 9999.")
    result, node = await flow.find_booking({"phone": "555 010 9999"}, fm)

    assert result == {"found": 0, "searched": "5 5 5, 0 1 0, 9 9 9 9"}
    assert node is None


async def test_rescheduling_never_offers_the_current_window(flow, fm, store):
    code = await found_one(flow, fm, store)
    await flow.verify_code({"code": code}, fm)
    await flow.start_reschedule({}, fm)

    result, _ = await flow.check_availability({"date": "2026-12-09"}, fm)

    assert "2026-12-09T08:00" not in [o["slot_id"] for o in result["options"]]


async def test_find_booking_only_searches_a_number_the_caller_said(flow, fm):
    result, node = await flow.find_booking({"phone": "555 019 9999"}, fm)

    assert "hasn't said" in result["error"]
    assert node is None


async def test_a_message_needs_a_name_a_real_number_and_what_it_is_about(flow, fm):
    # Seen live: record_callback with only the name, and empty phone and address.
    result, node = await flow.record_callback({"name": "Dana", "phone": "", "address": ""}, fm)
    assert result["still_needed"] == ["phone", "reason"]
    assert result["ask_next"] == "their phone number"
    assert node is None

    result, node = await flow.record_callback({"phone": "555 014 22334 5"}, fm)
    assert "error" in result and node is None

    result, node = await flow.record_callback(
        {"phone": "5550142233", "reason": "wants a quote"}, fm
    )
    assert node_name(node) == "wrap_up"
    assert node["pre_actions"][0]["text"].startswith("I've passed your message on")


async def test_a_made_up_address_is_left_out_of_a_message(flow, fm):
    # Seen live: with no address given, the model recorded the business's town.
    result, node = await flow.record_callback(
        {"name": "Dana Whitfield", "phone": "5550142233", "address": "Brookfield", "reason": "x"},
        fm,
    )

    assert result["status"] == "recorded"
    assert node_name(node) == "wrap_up"


# --- Transfers, failures and goodbyes -----------------------------------------------


def ending(node) -> list[str]:
    """The words an ending node says before it hangs up."""
    [action] = node["pre_actions"]
    assert action["type"] == "function"
    return action["lines"]


async def test_a_transfer_frees_the_held_window_and_records_why(flow, fm, store):
    await ready_to_hold(flow, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    result, node = await flow.transfer_to_human({"reason": "wants to talk to a plumber"}, fm)

    assert result == {"status": "transferring"}
    assert node_name(node) == "transfer"
    assert node["functions"] == [] and node["respond_immediately"] is False
    calls = flow.business.calls
    assert ending(node) == [calls.transfer.hold_message, calls.transfer.demo_message]
    assert fm.state["transfer"] == {"reason": "wants to talk to a plumber", "to": "(555) 010-4499"}
    assert "hold" not in fm.state
    slot = store.schedule.slot_for_key("2026-12-09T08:00")
    assert {o.slot: o.free for o in store.open_slots(slot.start.date(), 1)}[slot] == 2


async def test_an_emergency_gets_the_safety_advice_before_the_transfer(flow, fm):
    _, node = await flow.report_emergency({"what": "sewage backing up"}, fm)

    lines = ending(node)
    assert lines[0].startswith("If water is leaking, turn off the main water shutoff valve")
    assert lines[1] == flow.business.calls.transfer.hold_message
    assert fm.state["transfer"]["reason"] == "emergency: sewage backing up"


async def test_saying_goodbye_ends_the_call(flow, fm):
    _, node = await flow.end_call({}, fm)

    assert node_name(node) == "goodbye"
    assert ending(node) == ["Thanks for calling Northside Plumbing. Goodbye!"]


def tool(node_or_tools, name):
    """The handler Flows would run for a tool, failure counting included."""
    tools = node_or_tools["functions"] if isinstance(node_or_tools, dict) else node_or_tools
    return next(t for t in tools if t.name == name).handler


async def test_two_failed_caller_turns_in_a_row_go_to_a_person(flow, fm):
    await flow.start_booking({"issue": "leaky tap"}, fm)
    record = tool(flow.contact_node(), "record_contact_details")

    flow.caller_turn()
    result, node = await record({**CONTACT, "phone": "555 014 2233 01"}, fm)
    assert "error" in result and node is None
    # A second error in the same caller turn (the model retried) counts once.
    result, node = await record({**CONTACT, "phone": "555 014 2233 02"}, fm)
    assert "error" in result and node is None
    assert flow.failed_turns == 1

    flow.caller_turn()
    result, node = await record({**CONTACT, "phone": "555 014 2233 03"}, fm)

    assert result == {"status": "transferring"}
    assert node_name(node) == "transfer"
    assert fm.state["transfer"]["reason"].startswith(
        "couldn't help: the phone number '555 014 2233 03'"
    )


async def test_a_turn_that_goes_fine_starts_the_count_over(flow, fm):
    await flow.start_booking({"issue": "leaky tap"}, fm)
    record = tool(flow.contact_node(), "record_contact_details")

    flow.caller_turn()
    await record({**CONTACT, "phone": "555 014 2233 01"}, fm)
    flow.caller_turn()  # a turn with no failure in it
    flow.caller_turn()
    result, node = await record({**CONTACT, "phone": "555 014 2233 02"}, fm)

    assert "error" in result and node is None
    assert flow.failed_turns == 1


async def test_wrong_codes_have_their_own_limit_and_dont_count_as_failures(flow, fm, store):
    await found_one(flow, fm, store)
    verify = tool(flow.verify_node(), "verify_code")
    for _ in range(2):
        flow.caller_turn()
        result, node = await verify({"code": "K7P3"}, fm)
        assert "doesn't match" in result["error"] and node is None

    assert flow.failed_turns == 0


async def test_handing_over_can_be_turned_off(store, fm):
    business = load_business(DEFAULT_BUSINESS_FILE)
    transfer = replace(business.calls.transfer, after_failed_turns=0)
    business = replace(business, calls=replace(business.calls, transfer=transfer))
    flow = BookingFlow(business, AsyncCalendar(store), "call-1")
    record = tool(flow.contact_node(), "record_contact_details")

    for _ in range(3):
        flow.caller_turn()
        _, node = await record({**CONTACT, "phone": "555 014 2233 4"}, fm)
        assert node is None


# --- Spelling the surname back -------------------------------------------------------


async def test_a_common_surname_isnt_spelled(flow, fm):
    fm.hears("John Smith")
    await flow.start_booking({"issue": "leaky tap"}, fm)
    await flow.record_contact_details({**CONTACT, "name": "John Smith"}, fm)
    _, node = await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    assert node["pre_actions"][0]["text"].startswith("Let me read that back. John Smith. Phone")


async def test_a_corrected_surname_is_spelled_even_if_common(flow, fm):
    await flow.start_booking({"issue": "leaky tap"}, fm)
    await flow.record_contact_details({**CONTACT, "name": "John Smyth"}, fm)
    await flow.hold_slot({"slot_id": "2026-12-09T08:00"}, fm)

    _, node = await flow.correct_details({"name": "John Smith"}, fm)

    assert node["pre_actions"][0]["text"].startswith(
        "Let me read that back. John Smith, spelled S, M, I, T, H. Phone"
    )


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
    code = await found_one(flow, fm, store)
    await flow.verify_code({"code": code}, fm)
    await flow.start_reschedule({}, fm)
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


async def test_caller_text_reaches_node_text_as_written(flow, fm, store):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    store.confirm(hold.id, "earlier", details(name="{{ selected }}"))
    code = store.find("5550142233")[0].confirmation
    await flow.find_booking({"phone": "5550142233"}, fm)

    _, node = await flow.verify_code({"code": code}, fm)

    # Flows fills placeholders only in nodes that ask for it.
    assert not node.get("render_placeholders")
    assert "for {{ selected }}." in node["pre_actions"][0]["text"]
    assert "{{ selected }}" in node["task_messages"][0]["content"]


def test_optional_parameters_accept_null_and_required_ones_dont(flow):
    # GPT-OSS on Groq sends null for a parameter it has no value for, and
    # Groq rejects the whole request if the schema doesn't allow it.
    [record] = flow.contact_node()["functions"]
    assert record.properties["name"]["type"] == ["string", "null"]
    [check, hold] = flow.offer_node()["functions"]
    part = check.properties["part_of_day"]
    assert part["type"] == ["string", "null"] and "enum" not in part
    assert part["description"].endswith("One of: morning, afternoon, any.")
    assert hold.properties["slot_id"]["type"] == "string"
