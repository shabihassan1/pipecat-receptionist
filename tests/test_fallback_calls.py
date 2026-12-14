"""Whole calls that move to another LLM provider when the main one fails, with no API key.

Gemini is the main LLM and Groq the fallback, both scripted at the network:
everything above it is the bot's own (``FallbackLLM``, Pipecat's Gemini and
Groq services and their message conversion, Pipecat Flows, the tool handlers
and the calendar).
"""

from __future__ import annotations

import httpx
import openai
import pytest
from google.genai.errors import ClientError, ServerError
from scripted_llm import (
    ScriptedGemini,
    ScriptedOpenAI,
    call,
    fail,
    groq,
    rate_limited,
    say,
    scripted_llm,
)
from voice_harness import VoiceCall, quick_silence

from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar
from receptionist.config import DEFAULT_BUSINESS_FILE
from receptionist.resilience import COOLDOWN_SECS, FALLBACK_APOLOGY, FallbackLLM
from receptionist.text_call import TextCall

GPT_OSS = "openai/gpt-oss-120b"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def business():
    return load_business(DEFAULT_BUSINESS_FILE)


@pytest.fixture
def gemini(monkeypatch) -> ScriptedGemini:
    return ScriptedGemini().install(monkeypatch)


@pytest.fixture
def calendar(store) -> AsyncCalendar:
    return AsyncCalendar(store)


def server_error() -> ServerError:
    return ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})


def quota_error() -> ClientError:
    return ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})


def gemini_then_groq() -> tuple[FallbackLLM, ScriptedOpenAI]:
    """Gemini's main model, then Groq: LLM_PROVIDER=gemini, LLM_FALLBACK_PROVIDER=groq."""
    fallback = groq(GPT_OSS)
    script = ScriptedOpenAI().install(fallback)
    llm = scripted_llm(fallback_model=None, more=[fallback])
    llm._clock = FakeClock()
    return llm, script


def text_call(business, calendar, llm) -> TextCall:
    return TextCall(business, calendar, llm, settle_secs=0.05)


async def test_a_failed_turn_mid_call_is_answered_by_groq_with_the_same_context(
    business, calendar, gemini
):
    llm, groq_api = gemini_then_groq()
    async with text_call(business, calendar, llm) as c:
        gemini.next(call("start_booking", issue="clogged drain"), say("Sure. Your name?"))
        turn = await c.say("My drain is clogged.")
        assert turn.node == "booking_contact"

        # Gemini's quota runs out mid-call. Groq answers the same request,
        # calls the step's tool, and the flow moves on.
        gemini.next(fail(quota_error()))
        groq_api.next(
            call(
                "record_contact_details",
                name="Dana Whitfield",
                phone="5550142233",
                address="12 Alder Way, Elm Grove",
            ),
            say("Thanks, Dana. What day suits you?"),
        )
        turn = await c.say("Dana Whitfield, 555 014 2233, 12 Alder Way in Elm Grove.")

    assert turn.reply == "Thanks, Dana. What day suits you?"
    assert turn.errors == []
    assert FALLBACK_APOLOGY not in turn.reply
    assert [t.name for t in turn.tool_calls] == ["record_contact_details"]
    assert turn.node == "offer_slots"
    assert c.state["booking"]["name"] == "Dana Whitfield"

    first = groq_api.requests[0]
    # The conversation so far came along: the caller's first words and Gemini's reply.
    said = [m.get("content") for m in first.messages]
    assert "My drain is clogged." in said
    assert "Sure. Your name?" in said
    # The step's tools and its system instruction, as Flows set them.
    assert "record_contact_details" in first.tools
    assert business.name in first.system_instruction
    # Groq's own fixes apply on the fallback: GPT-OSS takes the developer role,
    # and optional parameters accept null.
    assert any(m.get("role") == "developer" for m in first.messages)
    [contact] = [
        t["function"]
        for t in groq_api.params[0]["tools"]
        if t["function"]["name"] == "record_contact_details"
    ]
    params = contact["parameters"]
    assert params["properties"]["name"]["type"] == ["string", "null"]


async def test_after_the_cooldown_the_call_goes_back_to_gemini(business, calendar, gemini):
    llm, groq_api = gemini_then_groq()
    async with text_call(business, calendar, llm) as c:
        gemini.next(fail(server_error()))
        groq_api.next(say("We're open seven to seven, Monday to Saturday."))
        turn = await c.say("When are you open?")
        assert turn.reply.startswith("We're open")

        # Gemini rests: the next turn goes straight to Groq.
        groq_api.next(say("Yes, we fix water heaters."))
        turn = await c.say("Do you fix water heaters?")
        assert turn.reply == "Yes, we fix water heaters."

        # Once the cooldown is over, Gemini is asked first again.
        llm._clock.now += COOLDOWN_SECS + 1
        gemini.next(say("Yes, we do."))
        turn = await c.say("And do you do drains?")
        assert turn.reply == "Yes, we do."

    assert [r.model for r in gemini.requests] == ["main-model", "main-model"]
    assert len(groq_api.requests) == 2
    assert groq_api.exhausted and gemini.exhausted
    assert llm.last_reply_model == "main-model"


async def test_a_provider_whose_key_is_rejected_is_not_asked_again(business, calendar, gemini):
    # Groq first, Gemini second. A 401 writes Groq off for good (Pipecat's
    # verdict), so the call carries on with Gemini without asking Groq again.
    main = groq(GPT_OSS)
    groq_api = ScriptedOpenAI().install(main)
    from scripted_llm import gemini as gemini_service

    llm = FallbackLLM([main, gemini_service("main-model")])
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    bad_key = openai.AuthenticationError(
        "Invalid API Key", response=httpx.Response(401, request=request), body=None
    )
    async with text_call(business, calendar, llm) as c:
        groq_api.next(fail(bad_key))
        gemini.next(say("We're open seven to seven."))
        first = await c.say("When are you open?")
        gemini.next(say("Yes, we do."))
        second = await c.say("Do you do drains?")

    assert (first.reply, second.reply) == ("We're open seven to seven.", "Yes, we do.")
    assert len(groq_api.requests) == 1
    assert not main.is_usable


# --- What the caller hears -----------------------------------------------------------


@pytest.fixture
def quick_business():
    return quick_silence(load_business(DEFAULT_BUSINESS_FILE), 1.0)


async def test_the_caller_hears_groqs_answer_and_no_apology(quick_business, calendar, gemini):
    llm, groq_api = gemini_then_groq()
    async with VoiceCall(quick_business, calendar, llm) as c:
        await c.wait_for_quiet()
        gemini.next(fail(server_error()))
        groq_api.next(say("Yes, we fix water heaters. Would you like a visit?"))
        await c.speak("Do you fix water heaters?")
        await c.wait_until_saying("Would you like a visit?")

    assert FALLBACK_APOLOGY not in c.heard()
    assert "Yes, we fix water heaters." in c.said()


async def test_when_both_providers_fail_the_caller_hears_the_apology_then_a_person(
    quick_business, calendar, gemini
):
    transfer = quick_business.calls.transfer
    llm, groq_api = gemini_then_groq()
    async with VoiceCall(quick_business, calendar, llm) as c:
        await c.wait_for_quiet()
        gemini.next(fail(quota_error()))
        groq_api.next(fail(rate_limited()))
        await c.speak("Do you fix water heaters?")
        await c.wait_until(lambda: FALLBACK_APOLOGY in c.heard())
        await c.wait_for_quiet()
        # Both rest now, and both are asked again in order, and both fail.
        gemini.next(fail(quota_error()))
        groq_api.next(fail(rate_limited()))
        await c.speak("Do you fix water heaters?")
        await c.wait_until(lambda: c.ended)

    # One apology, then the hand-over instead of a second one.
    assert c.heard().count(FALLBACK_APOLOGY) == 1
    assert c.said()[-2:] == [transfer.hold_message, transfer.demo_message]
    assert len(gemini.requests) == 2 and len(groq_api.requests) == 2
