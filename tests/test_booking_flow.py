"""Whole calls, scripted end to end, with no API key.

The model is scripted (see ``scripted_llm.py``); everything else is real: the
Gemini service with its fallback chain, Pipecat Flows, the tool handlers and a
SQLite calendar on disk. Each test walks one path through the call and then
checks the calendar itself, not just what the bot said.
"""

from __future__ import annotations

import pytest
from google.genai.errors import ServerError
from scripted_llm import ScriptedGemini, call, call_saying, fail, say, scripted_llm
from support import details

from receptionist.booking.speech import spell_code
from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar, SQLiteCalendarStore
from receptionist.config import DEFAULT_BUSINESS_FILE
from receptionist.text_call import TextCall, result_of

PHONE = "555 014 2233"


def first_option(result):
    return result["options"][0]["slot_id"]


@pytest.fixture
def business():
    return load_business(DEFAULT_BUSINESS_FILE)


@pytest.fixture
def model(monkeypatch) -> ScriptedGemini:
    return ScriptedGemini().install(monkeypatch)


@pytest.fixture
def calendar(store) -> AsyncCalendar:
    return AsyncCalendar(store)


def text_call(business, calendar, **kwargs) -> TextCall:
    # The scripted model answers at once, so a short settle time is plenty.
    return TextCall(business, calendar, scripted_llm(), settle_secs=0.05, **kwargs)


async def book_up_to_read_back(c: TextCall, model: ScriptedGemini, day="2026-12-09"):
    """The common start of a booking: issue, details, a window offered and held."""
    model.next(call("start_booking", issue="leaking kitchen faucet"), say("Sure. Your name?"))
    turn = await c.say("My kitchen faucet is leaking. Can someone come out?")
    assert turn.node == "booking_contact"

    model.next(
        call("record_contact_details", name="Dana Whitfield", phone=PHONE, address="12 Alder Way"),
        say("What day suits you?"),
    )
    turn = await c.say("Dana Whitfield, 555 014 2233, 12 Alder Way in Elm Grove.")
    assert turn.node == "offer_slots"

    model.next(
        call("check_availability", date=day, part_of_day="morning"),
        say("I have tomorrow between 8 and 10, or 10 and noon."),
    )
    turn = await c.say("Tomorrow morning, please.")
    assert turn.node == "offer_slots"
    return result_of(turn.tool_calls[0])


async def test_a_caller_books_a_visit(business, calendar, store, model):
    async with text_call(business, calendar) as c:
        offered = await book_up_to_read_back(c, model)
        assert [o["slot_id"] for o in offered["options"]] == [
            "2026-12-09T08:00",
            "2026-12-09T10:00",
        ]
        assert offered["options"][0]["say"] == (
            "tomorrow, Wednesday the 9th, between 8 and 10 in the morning"
        )

        model.next(call("hold_slot", slot_id=first_option))
        turn = await c.say("Eight to ten works.")
        assert turn.node == "read_back"
        # The read-back is fixed speech: the caller hears it even if the model
        # would have failed, and it needs no second LLM request.
        assert turn.llm_requests == 1
        assert turn.reply.startswith(
            "Let me read that back. Dana Whitfield, spelled W, H, I, T, F, I, E, L, D. "
            "Phone 5 5 5, 0 1 4, 2 2 3 3, at 12 Alder Way"
        )
        assert turn.reply.strip().endswith("Is that all correct?")

        model.next(call("confirm_booking"))
        turn = await c.say("Yes, that's all right.")

    assert turn.node == "wrap_up"
    booked = result_of(turn.tool_calls[0])
    assert booked["status"] == "booked"
    # The confirmation is fixed speech, so it needed no second LLM request.
    assert turn.llm_requests == 1
    assert turn.reply.startswith(
        "You're booked for tomorrow, Wednesday the 9th, between 8 and 10 in the morning. "
        f"Your confirmation code is {booked['say_code']}."
    )
    # The next step's task repeats it, so the model knows what the caller heard.
    last = c.context.get_messages()[-1]
    assert last["role"] == "developer" and booked["say_code"] in last["content"]
    [appointment] = store.find("5550142233")
    assert appointment.confirmation == booked["confirmation_code"]
    assert appointment.slot.key == "2026-12-09T08:00"
    assert appointment.details.name == "Dana Whitfield"
    assert appointment.details.issue == "leaking kitchen faucet"
    assert model.exhausted


async def test_confirm_booking_is_only_ever_offered_in_the_read_back(business, calendar, model):
    async with text_call(business, calendar) as c:
        await book_up_to_read_back(c, model)
        model.next(call("hold_slot", slot_id=first_option))
        await c.say("Eight to ten.")
        model.next(call("confirm_booking"))
        await c.say("Yes.")

    offered_confirm = [r for r in model.requests if "confirm_booking" in r.tools]
    # One request in the read-back: the caller's yes. The read-back itself is
    # fixed speech, so it needs no request.
    assert len(offered_confirm) == 1
    assert offered_confirm[0].tools.count("confirm_booking") == 1
    for request in model.requests:
        assert "report_emergency" in request.tools
        # The system instruction carries today's date for "tomorrow".
        assert "Tuesday, December 8, 2026" in request.system_instruction


async def test_a_window_taken_mid_call_is_offered_again_elsewhere(
    business, calendar, store, model, tmp_path, rules, clock
):
    async with text_call(business, calendar) as c:
        offered = await book_up_to_read_back(c, model)
        wanted = first_option(offered)

        # While this caller decides, two other callers book that window full.
        other = SQLiteCalendarStore(store.path, rules, clock=clock)
        for caller in ("other-1", "other-2"):
            hold = other.hold(other.schedule.slot_for_key(wanted), caller)
            other.confirm(hold.id, caller, details(name="Someone Else", phone="5550199999"))

        model.next(
            call("hold_slot", slot_id=wanted),
            say("Sorry, that one was just taken. I have 10 to noon."),
        )
        turn = await c.say("Eight to ten, please.")
        taken = result_of(turn.tool_calls[0])
        assert taken["status"] == "taken"
        assert wanted not in [o["slot_id"] for o in taken["options"]]
        assert turn.node == "offer_slots"

        model.next(call("hold_slot", slot_id=first_option))
        turn = await c.say("Ten to noon is fine.")
        assert turn.node == "read_back"
        model.next(call("confirm_booking"))
        await c.say("Yes.")

    [mine] = store.find("5550142233")
    assert mine.slot.key == "2026-12-09T10:00"
    # The full window still has exactly its two technicians' worth of visits.
    assert len(store.find("5550199999")) == 2


async def find_existing(c: TextCall, model: ScriptedGemini):
    """Look the visit up by phone number. Riley then asks for its code."""
    model.next(call("manage_booking"), say("What number is it under?"))
    turn = await c.say("I need to change my appointment.")
    assert turn.node == "find_booking"
    model.next(call("find_booking", phone="(555) 014-2233"))
    turn = await c.say("It's 555 014 2233.")
    assert turn.node == "verify_code"
    # Fixed words, and nothing about the visit until the code matches.
    assert turn.reply.startswith("I found a visit booked under that number.")
    assert "Wednesday" not in turn.reply and "Dana" not in turn.reply
    return turn


async def verify(c: TextCall, model: ScriptedGemini, code: str):
    """Say the visit's code, letter by letter as a caller would."""
    spoken = spell_code(code)  # "K as in kilo, 7, ..."
    model.next(call("verify_code", code=spoken))
    turn = await c.say(f"It's {spoken}.")
    assert turn.node == "existing_booking"
    assert turn.reply.startswith(
        "Thanks, that matches. Your visit is tomorrow, Wednesday the 9th, between 8 and 10 "
        "in the morning, for Dana Whitfield."
    )
    return turn


async def test_a_caller_reschedules(business, calendar, store, model):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier-call")
    original = store.confirm(hold.id, "earlier-call", details())

    async with text_call(business, calendar) as c:
        await find_existing(c, model)
        await verify(c, model, original.confirmation)
        model.next(
            call("start_reschedule"),
            call("check_availability", date="2026-12-10"),
            say("Thursday I have 8 to 10, 10 to noon, or noon to 2."),
        )
        turn = await c.say("Can you move it to Thursday?")
        assert turn.node == "offer_slots"
        offered = result_of(turn.tool_calls[-1])
        assert all(o["slot_id"].startswith("2026-12-10") for o in offered["options"])

        model.next(call("hold_slot", slot_id=first_option))
        turn = await c.say("The first one.")
        assert turn.node == "confirm_reschedule"
        model.next(call("confirm_reschedule"))
        turn = await c.say("Yes, please.")

    moved = result_of(turn.tool_calls[0])
    assert moved["status"] == "moved"
    [appointment] = store.find("5550142233")
    assert appointment.slot.key == "2026-12-10T08:00"
    assert appointment.confirmation == moved["confirmation_code"] != original.confirmation
    assert appointment.details == original.details


async def test_a_caller_cancels_after_confirming(business, calendar, store, model):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier-call")
    original = store.confirm(hold.id, "earlier-call", details())

    async with text_call(business, calendar) as c:
        await find_existing(c, model)
        await verify(c, model, original.confirmation)
        model.next(call("start_cancellation"))
        turn = await c.say("I'd like to cancel it.")
        assert turn.node == "confirm_cancellation"
        # Nothing is cancelled until the caller says yes.
        assert store.find("5550142233") == [original]

        model.next(call("confirm_cancellation"))
        turn = await c.say("Yes, cancel it.")

    assert turn.node == "wrap_up"
    assert turn.reply.startswith("Done. Your visit tomorrow, Wednesday the 9th")
    assert store.find("5550142233") == []


async def test_an_emergency_mid_booking_is_transferred_to_the_on_call_team(
    business, calendar, store, model
):
    async with text_call(business, calendar) as c:
        offered = await book_up_to_read_back(c, model)
        model.next(call("hold_slot", slot_id=first_option(offered)))
        await c.say("Eight to ten.")

        model.next(call("report_emergency", what="burst pipe"))
        turn = await c.say("Wait, a pipe just burst and water is everywhere!")

    assert turn.node == "transfer"
    # Safety advice first, then the hold message, both fixed words that an
    # interruption can't cut off, then the demo's explanation.
    calls = business.calls
    safety = " ".join(business.emergency.caller_safety.split())
    assert turn.protected == [safety, calls.transfer.hold_message, calls.transfer.demo_message]
    assert c.ended
    assert c.call.call_end.reason == "transfer"
    assert c.state["transfer"] == {"reason": "emergency: burst pipe", "to": "(555) 010-4499"}
    # The window this call was holding is handed back at once.
    slot = store.schedule.slot_for_key("2026-12-09T08:00")
    assert {o.slot: o.free for o in store.open_slots(slot.start.date(), 1)}[slot] == 2
    assert store.find("5550142233") == []


def server_error() -> ServerError:
    return ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})


async def test_a_failed_tool_calling_request_is_retried_on_the_fallback(
    business, calendar, store, model
):
    # The resilience layer covers tool calls too: the main model's 503 on the
    # request that should call start_booking is retried on the fallback.
    async with text_call(business, calendar) as c:
        model.next(
            fail(server_error()),
            call("start_booking", issue="clogged drain"),
            say("Sure. Your name?"),
        )
        turn = await c.say("My drain is clogged.")

    assert turn.node == "booking_contact"
    assert [t.name for t in turn.tool_calls] == ["start_booking"]
    assert [r.model for r in model.requests[:2]] == ["main-model", "fallback-model"]


async def test_a_model_that_invents_contact_details_is_sent_back_to_ask(
    business, calendar, store, model
):
    # Replays a live run: given only a name, the model filled in the business's
    # own phone number and address and tried to move on.
    async with text_call(business, calendar) as c:
        model.next(call("start_booking", issue="leaking faucet"), say("Your name?"))
        await c.say("My faucet is leaking.")

        model.next(
            call(
                "record_contact_details",
                name="Dana Whitfield",
                phone="555-010-4477",
                address="2140 Larch Street, Unit 3, Brookfield",
            ),
            say("And your phone number?"),
        )
        turn = await c.say("Dana Whitfield.")
        assert "business's own number" in result_of(turn.tool_calls[0])["error"]
        assert turn.node == "booking_contact"

        model.next(
            call("record_contact_details", name="Dana Whitfield", phone=PHONE, address="12 Alder"),
            say("What day suits you?"),
        )
        turn = await c.say("555 014 2233, and it's 12 Alder Way.")
        assert turn.node == "offer_slots"
        assert c.state["booking"]["phone"] == "5550142233"


@pytest.mark.parametrize("name", ["{{ selected }}", "Dana {{ nope.at_all }}"])
async def test_a_placeholder_in_stored_text_is_said_as_written(
    business, calendar, store, model, name
):
    # Flows fills {{ }} placeholders in node text from its state. "selected"
    # holds this call's verified code, and an unknown key would stop the
    # step change with an error. This name comes from the calendar, not
    # through a tool argument, so it isn't stripped on the way in.
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier-call")
    original = store.confirm(hold.id, "earlier-call", details(name=name))

    async with text_call(business, calendar) as c:
        await find_existing(c, model)
        model.next(call("verify_code", code=original.confirmation))
        turn = await c.say(f"It's {original.confirmation}.")

    assert turn.node == "existing_booking"
    assert f"for {name}." in turn.reply
    assert original.confirmation not in turn.reply


async def test_a_placeholder_in_what_the_caller_says_never_becomes_state(business, calendar, model):
    async with text_call(business, calendar) as c:
        model.next(call("start_booking", issue="{{ booking.phone }} leak"), say("Your name?"))
        await c.say("My {{ booking.phone }} leak.")
        model.next(
            call(
                "record_contact_details",
                name="{{ booking.phone }}",
                phone=PHONE,
                address="12 Alder Way {{ mode }}",
            ),
            say("What day suits you?"),
        )
        turn = await c.say("{{ booking.phone }}, 555 014 2233, 12 Alder Way {{ mode }}.")

    assert turn.node == "offer_slots"
    booking = c.state["booking"]
    assert "5550142233" not in booking["name"] and "{" not in booking["name"]
    assert booking["address"] == "12 Alder Way  mode"


async def test_a_reply_that_asks_and_saves_asks_only_once(business, calendar, model):
    # Seen live: the model asked "And your phone number?" while saving just
    # the name, and then asked again on the tool's result.
    async with text_call(business, calendar) as c:
        model.next(call("start_booking", issue="leak"), say("Sure. Your name?"))
        await c.say("My faucet is leaking.")

        model.next(
            call_saying(
                "Thanks, Dana. And your phone number?",
                "record_contact_details",
                name="Dana Whitfield",
                phone="",
                address="",
            )
        )
        turn = await c.say("Dana Whitfield.")

        assert turn.node == "booking_contact"
        assert turn.llm_requests == 1
        assert turn.reply == "Thanks, Dana. And your phone number?"
        assert result_of(turn.tool_calls[0])["still_needed"] == ["phone", "address"]

        # A reply that only saves gets to ask the next question on the result.
        model.next(call("record_contact_details", phone=PHONE), say("And the address?"))
        turn = await c.say("555 014 2233.")

        assert turn.llm_requests == 2
        assert turn.reply == "And the address?"
        assert model.exhausted
