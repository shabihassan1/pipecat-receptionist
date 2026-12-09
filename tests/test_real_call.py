"""Silence, noise, barge-in and transfers, with timed speech and no API key.

These run whole calls through ``voice_harness.VoiceCall``: the bot's own
pipeline and flow, Pipecat's turn-taking and output transport, a scripted
model and a silent voice that takes as long as real speech. The silence
timeout is cut to one second so the tests stay quick.
"""

from __future__ import annotations

import asyncio

import pytest
from google.genai.errors import ServerError
from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from scripted_llm import ScriptedGemini, call, fail, say, scripted_llm, slowly
from support import details
from voice_harness import VoiceCall, quick_silence

from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar
from receptionist.call import INTERRUPTED_BY_NOISE
from receptionist.config import DEFAULT_BUSINESS_FILE
from receptionist.resilience import FALLBACK_APOLOGY

ASK_AFTER = 1.0


@pytest.fixture
def business():
    return quick_silence(load_business(DEFAULT_BUSINESS_FILE), ASK_AFTER)


@pytest.fixture
def model(monkeypatch) -> ScriptedGemini:
    return ScriptedGemini().install(monkeypatch)


@pytest.fixture
def calendar(store) -> AsyncCalendar:
    return AsyncCalendar(store)


def voice_call(business, calendar) -> VoiceCall:
    return VoiceCall(business, calendar, scripted_llm())


def server_error() -> ServerError:
    return ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})


def kinds(c: VoiceCall, *wanted: str) -> list[tuple[str, str]]:
    return [(e.kind, e.text) for e in c.events if e.kind in wanted]


# --- Silence ---------------------------------------------------------------------


async def test_a_silent_caller_is_asked_twice_then_the_call_ends(business, calendar, model):
    silence = business.calls.silence
    async with voice_call(business, calendar) as c:
        await c.wait_until(lambda: c.ended, timeout=15)

    spoken = [text for kind, text in kinds(c, "fixed speech")]
    assert spoken == [
        business.greeting,
        silence.still_there,
        silence.still_there,
        silence.goodbye,
    ]
    assert c.call.call_end.reason == "silence"
    # The goodbye can't be cut off, and the call ends after it is heard.
    goodbye = next(e for e in c.events if e.text == silence.goodbye)
    assert goodbye.interruptible is False
    assert c.events[-1].kind == "ended"
    # Each question waits out the whole silence after Riley stops speaking.
    stops = [e.at for e in c.events if e.kind == "bot stopped"]
    asks = [e.at for e in c.events if e.kind == "fixed speech" and e.text == silence.still_there]
    for asked, stopped in zip(asks, stops, strict=False):
        assert asked - stopped >= ASK_AFTER - 0.05
    # No model request: the questions and the goodbye are fixed words.
    assert model.requests == []


async def test_words_from_the_caller_start_the_count_over(business, calendar, model):
    still_there = business.calls.silence.still_there
    async with voice_call(business, calendar) as c:
        await c.wait_until(lambda: still_there in c.said())
        await c.wait_for_quiet()
        model.next(say("Yes, we serve Elm Grove."))
        await c.speak("Yes, I'm here. Do you serve Elm Grove?")
        await c.wait_until(lambda: "Yes, we serve Elm Grove." in c.said())
        # Two more questions before a goodbye: the count started over.
        await c.wait_until(lambda: c.said().count(still_there) == 3)
        assert not c.call.call_end.ending
        assert c.call.silence.asked == 2


async def test_silence_isnt_timed_while_riley_speaks(business, calendar, model):
    long_reply = " ".join(["We are open on weekdays from seven to six."] * 4)  # about 1.8 s
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(say(long_reply))
        await c.speak("When are you open?")
        await c.wait_until(lambda: any(e.kind == "idle" for e in c.events))

    started = next(e.at for e in c.events if e.kind == "said" and e.text.startswith("We are"))
    stopped = next(e.at for e in c.events if e.kind == "bot stopped" and e.at > started)
    idle = next(e.at for e in c.events if e.kind == "idle")
    # The reply lasts longer than the silence timeout, and only the quiet
    # after it counts.
    assert stopped - started > ASK_AFTER
    assert idle - stopped >= ASK_AFTER - 0.05


async def test_silence_isnt_timed_while_the_model_answers_a_tool_result(business, calendar, model):
    # The tool runs, the flow moves to the contact step, and the model takes
    # longer than the silence timeout to answer. Riley must not ask "are you
    # still there?" while she is the one who hasn't answered yet.
    still_there = business.calls.silence.still_there
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(
            call("start_booking", issue="leaking faucet"),
            slowly(say("Sure. What's your name?"), ASK_AFTER + 0.6),
        )
        await c.speak("My kitchen faucet is leaking.")
        await c.wait_until(lambda: "What's your name?" in c.said())
        assert still_there not in c.said()
        # And after the reply, the silence is timed again.
        await c.wait_until(lambda: still_there in c.said())

    assert c.call.flow_manager.current_node == "booking_contact"


async def test_silence_is_timed_again_after_fixed_speech_from_a_tool(
    business, calendar, model, store
):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    store.confirm(hold.id, "earlier", details())
    still_there = business.calls.silence.still_there
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(call("manage_booking"), say("What number is it under?"))
        await c.speak("I need to change my visit.")
        await c.wait_until(lambda: "What number is it under?" in c.said())
        # find_booking moves to a step that opens with fixed words and no
        # model request: the tool's result asks for no LLM run (run_llm=False).
        model.next(call("find_booking", phone="555 014 2233"))
        await c.speak("It's 555 014 2233.")
        await c.wait_until(lambda: any(s.startswith("I found a visit") for s in c.said()))
        await c.wait_until(lambda: still_there in c.said())

    found = next(e.at for e in c.events if e.text.startswith("I found a visit"))
    asked = next(e.at for e in c.events if e.kind == "fixed speech" and e.text == still_there)
    assert asked > found
    assert model.exhausted


# --- Noise and barge-in ---------------------------------------------------------------


async def test_a_cough_that_cuts_riley_off_doesnt_leave_silence(business, calendar, model):
    long_reply = " ".join(["Drain cleaning runs from one twenty-five to two fifty."] * 4)
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(say(long_reply))
        await c.speak("How much is drain cleaning?")
        await c.wait_until_saying("Drain cleaning runs")
        model.next(say("As I was saying, drain cleaning is one twenty-five to two fifty."))
        await c.noise()
        await c.wait_until(lambda: any(s.startswith("As I was saying") for s in c.said()))

    assert any(e.kind == "interrupted" for e in c.events)
    # The model was told what happened, and nothing was written as the caller's words.
    recovery = model.requests[-1]
    assert recovery.messages[-1] == {"role": "developer", "content": INTERRUPTED_BY_NOISE}
    user_turns = [m for m in recovery.messages if m.get("role") == "user"]
    assert [m["content"] for m in user_turns] == ["How much is drain cleaning?"]


async def test_the_caller_can_still_talk_over_riley(business, calendar, model):
    long_reply = " ".join(
        ["Our hours are seven to six on weekdays and eight to two on Saturday."] * 4
    )
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(say(long_reply))
        await c.speak("What are your hours?")
        await c.wait_until_saying("Our hours")
        model.next(say("Sure, what's your address?"))
        await c.speak("Sorry, actually, do you come out to Millbrook?")
        await c.wait_until(lambda: "Sure, what's your address?" in c.said())

    interrupted = next(e.at for e in c.events if e.kind == "interrupted")
    reply_started = next(e.at for e in c.events if e.text.startswith("Our hours"))
    # Cut off well before the long reply would have finished.
    assert interrupted - reply_started < 1.5
    assert model.requests[-1].messages[-1]["content"] == (
        "Sorry, actually, do you come out to Millbrook?"
    )


# --- Transfers -------------------------------------------------------------------------


async def test_please_hold_cant_be_cut_off_and_the_demo_then_hangs_up(business, calendar, model):
    transfer = business.calls.transfer
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(call("transfer_to_human", reason="wants to speak to a plumber"))
        await c.speak("Can I talk to a real person, please?")
        await c.wait_until(lambda: transfer.hold_message in c.said() or c.ended)
        # The caller talks over "please hold": nothing is interrupted.
        await c.speak("Hello? Are you transferring me?", secs=0.2)
        await c.wait_until(lambda: c.ended)

    assert c.said()[-2:] == [transfer.hold_message, transfer.demo_message]
    ending = [e for e in c.events if e.text in (transfer.hold_message, transfer.demo_message)]
    assert all(e.interruptible is False for e in ending)
    hold_at = ending[0].at
    assert not [e for e in c.events if e.kind == "interrupted" and e.at > hold_at]
    assert c.call.call_end.reason == "transfer"
    assert c.call.flow_manager.state["transfer"]["reason"] == "wants to speak to a plumber"
    # The model wasn't asked again after the transfer, despite the caller talking.
    assert model.exhausted and len(model.requests) == 1


async def test_two_turns_the_model_cant_answer_go_to_a_person(business, calendar, model):
    transfer = business.calls.transfer
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(fail(server_error()), fail(server_error()))
        await c.speak("Do you fix water heaters?")
        await c.wait_until(lambda: FALLBACK_APOLOGY in c.heard())
        await c.wait_for_quiet()
        model.next(fail(server_error()), fail(server_error()))
        await c.speak("Do you fix water heaters?")
        await c.wait_until(lambda: c.ended)

    # One apology, then the hand-over instead of a second one.
    assert c.heard().count(FALLBACK_APOLOGY) == 1
    assert c.said()[-2:] == [transfer.hold_message, transfer.demo_message]
    assert c.call.flow_manager.state["transfer"]["reason"] == "the AI receptionist kept failing"


# --- Pauses in phone numbers ------------------------------------------------------------

NUMBER_IN_PARTS = ["It's five five five,", "zero one four,", "two two three three."]


async def read_number_with_pauses(c: VoiceCall, pause: float = 0.6) -> None:
    """The caller reads a number in three groups, pausing between them."""
    for i, part in enumerate(NUMBER_IN_PARTS):
        if i:
            await asyncio.sleep(pause)
        await c.speak(part, secs=0.4)


def caller_turns_after(model: ScriptedGemini, first_request: int) -> list[str]:
    """The caller messages the model saw in its last request, from a point on."""
    messages = model.requests[-1].messages
    return [m["content"] for m in messages if m.get("role") == "user"][first_request:]


async def test_a_number_read_with_pauses_is_one_turn_where_details_are_asked(
    business, calendar, model
):
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(call("start_booking", issue="leaking faucet"), say("What's your number?"))
        await c.speak("My faucet is leaking.")
        await c.wait_until(lambda: "What's your number?" in c.said())
        await c.wait_for_quiet()
        assert c.call.detail_pauses.pause_secs == business.calls.detail_pause_secs
        requests_before = len(model.requests)

        model.next(say("And the address?"))
        await read_number_with_pauses(c)
        await c.wait_until(lambda: "And the address?" in c.said())

    # One request, after the whole number, with the number as one caller turn.
    assert len(model.requests) == requests_before + 1
    assert caller_turns_after(model, 1) == [" ".join(NUMBER_IN_PARTS)]
    # Each caller turn starts with one interruption: two turns, so two. A
    # number split into three turns would have had four.
    assert len([e for e in c.events if e.kind == "interrupted"]) == 2


async def test_elsewhere_a_pause_still_ends_the_turn_quickly(business, calendar, model):
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        assert c.call.detail_pauses.pause_secs == 0
        model.next(say("One."), say("Two."), say("Three."))
        await read_number_with_pauses(c)
        await c.wait_until(lambda: len(model.requests) == 3 and not c.speaking, timeout=15)

    # In triage the same pauses end the turn each time, as before.
    assert len(model.requests) == 3


async def test_a_stray_transcript_with_no_words_doesnt_interrupt_riley(business, calendar, model):
    # Seen live (issue 7306): a late transcript segment started a new turn,
    # cancelled Riley's reply, and with no words in it, held the turn open for
    # the whole stop timeout.
    long_reply = " ".join(["We are open on weekdays from seven to six."] * 4)
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(say(long_reply))
        await c.speak("When are you open?")
        await c.wait_until_saying("We are open")
        interruptions = len([e for e in c.events if e.kind == "interrupted"])
        await c.late_transcript(InterimTranscriptionFrame("please", "caller", ""))
        await c.late_transcript(TranscriptionFrame("  ", "caller", "", finalized=True))
        await c.wait_for_quiet()

    assert len([e for e in c.events if e.kind == "interrupted"]) == interruptions
    assert c.said().count("We are open on weekdays from seven to six.") == 4
    assert model.exhausted and len(model.requests) == 1


async def test_a_late_transcript_with_words_still_reaches_riley(business, calendar, model):
    # Speech VAD missed still starts a turn, as with Pipecat's default.
    async with voice_call(business, calendar) as c:
        await c.wait_for_quiet()
        model.next(say("Yes, we do."))
        await c.late_transcript(TranscriptionFrame("Do you serve Millbrook?", "caller", ""))
        await c.wait_until(lambda: "Yes, we do." in c.said())

    assert model.requests[-1].messages[-1]["content"] == "Do you serve Millbrook?"


async def test_a_spoken_reschedule_says_each_fixed_line_once(business, calendar, model, store):
    hold = store.hold(store.schedule.slot_for_key("2026-12-09T08:00"), "earlier")
    code = store.confirm(hold.id, "earlier", details()).confirmation

    async def turn(text: str, *steps, until: str) -> None:
        await c.wait_for_quiet()
        model.next(*steps)
        await c.speak(text)
        await c.wait_until_saying(until)

    async with voice_call(business, calendar) as c:
        await turn(
            "I need to move my visit.",
            call("manage_booking"),
            say("What number?"),
            until="What number?",
        )
        await turn(
            "555 014 2233.", call("find_booking", phone="5550142233"), until="I found a visit"
        )
        await turn(f"It's {code}.", call("verify_code", code=code), until="Thanks, that matches.")
        await turn(
            "Friday, please.",
            call("start_reschedule"),
            call("check_availability", date="2026-12-11"),
            say("Friday I have 8 to 10."),
            until="Friday I have",
        )
        await turn(
            "Yes, 8 to 10.",
            call("hold_slot", slot_id=lambda r: r["options"][0]["slot_id"]),
            until="Just to confirm",
        )
        await turn("Yes.", call("confirm_reschedule"), until="Done.")
        await c.wait_for_quiet()

    said = c.said()
    assert len(said) == len(set(said)), said
    [moved] = store.find("5550142233")
    assert moved.slot.key == "2026-12-11T08:00"


async def test_without_the_gemini_layer_a_failed_request_still_gets_an_answer(
    business, calendar, model
):
    # Groq, OpenAI, Anthropic: Pipecat reports a failed request and says
    # nothing, and with no speech the silence timer wouldn't start either.
    transfer = business.calls.transfer
    still_there = business.calls.silence.still_there
    async with VoiceCall(business, calendar, scripted_llm(resilient=False)) as c:
        await c.wait_for_quiet()
        model.next(fail(server_error()))
        await c.speak("Do you fix water heaters?")
        await c.wait_until(lambda: FALLBACK_APOLOGY in c.heard())
        # The apology is speech, so the silence is timed again after it.
        await c.wait_until(lambda: still_there in c.said())
        await c.wait_for_quiet()
        model.next(fail(server_error()))
        await c.speak("Do you fix water heaters?")
        await c.wait_until(lambda: c.ended)

    assert c.heard().count(FALLBACK_APOLOGY) == 1
    assert c.said()[-2:] == [transfer.hold_message, transfer.demo_message]
