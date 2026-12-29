"""When the main voice fails, the backup says what was lost and carries on."""

import asyncio

import pytest
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.errors import ErrorCategory
from scripted_llm import ScriptedGemini, scripted_llm
from voice_harness import TimedSilentTTS, VoiceCall

from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar
from receptionist.config import DEFAULT_BUSINESS_FILE
from receptionist.voice import FallbackTTS

FINE, ERROR, SILENT, HANGS = "fine", "error", "silent", "hangs"


class Voice(TimedSilentTTS):
    """A voice that works, or fails in one of the ways real ones do, line by line."""

    def __init__(self, *lines: str) -> None:
        super().__init__()
        self._plan = list(lines) or [FINE]
        self.said: list[str] = []

    async def run_tts(self, text: str, context_id: str):
        how = self._plan.pop(0) if len(self._plan) > 1 else self._plan[0]
        if how == ERROR:
            yield ErrorFrame("no credits", category=ErrorCategory.QUOTA)
        elif how == HANGS:
            await asyncio.sleep(4)
        elif how == FINE:
            self.said.append(text)
            async for frame in super().run_tts(text, context_id):
                yield frame


def reply(*pieces: str) -> list:
    return [LLMFullResponseStartFrame(), *map(LLMTextFrame, pieces), LLMFullResponseEndFrame()]


async def play(main: Voice, *frames) -> tuple[FallbackTTS, list, list]:
    tts = FallbackTTS(main, Voice(), timeout_secs=0.4)
    down, up = await run_test(tts, frames_to_send=[*frames, SleepFrame(sleep=0.8)])
    return tts, down, up


def heard(frames: list) -> bool:
    return any(isinstance(f, TTSAudioRawFrame) for f in frames)


async def test_a_voice_that_works_is_the_only_one_heard():
    tts, down, _ = await play(Voice(), TTSSpeakFrame("Hello."), *reply("How can I help?"))

    assert tts.main.said == ["Hello.", "How can I help?"]
    assert tts.backup.said == []
    assert heard(down)


@pytest.mark.parametrize("how", [ERROR, SILENT, HANGS])
async def test_the_backup_says_the_lost_lines_in_order(how):
    tts, down, up = await play(
        Voice(how), TTSSpeakFrame("Hello."), SleepFrame(sleep=0.1), *reply("How can I help?")
    )

    assert tts.backup.said == ["Hello.", "How can I help?"]
    assert heard(down)
    # Nobody else has to deal with it.
    assert not [f for f in up if isinstance(f, ErrorFrame)]


async def test_a_voice_that_fails_mid_call_doesnt_come_back():
    tts, *_ = await play(
        Voice(FINE, ERROR, FINE),
        TTSSpeakFrame("Hello."),
        SleepFrame(sleep=0.3),
        *reply("Your name?"),
        SleepFrame(sleep=0.5),
        *reply("Your number?"),
    )

    assert tts.main.said == ["Hello."]  # not repeated
    assert tts.backup.said == ["Your name?", "Your number?"]


async def test_the_goodbye_is_heard_even_if_the_voice_fails_on_it():
    tts = FallbackTTS(Voice(ERROR), Voice(), timeout_secs=0.4)

    down, _ = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Goodbye!"), EndFrame()], send_end_frame=False
    )

    assert tts.backup.said == ["Goodbye!"]
    assert heard(down)


async def test_lines_the_caller_talked_over_are_not_said_later():
    hold = TTSSpeakFrame("Please hold.")
    hold.interruptible = False

    tts, *_ = await play(
        Voice(HANGS),
        TTSSpeakFrame("We open at seven."),
        hold,
        SleepFrame(sleep=0.1),
        InterruptionFrame(),
    )

    assert tts.backup.said == ["Please hold."]


async def test_a_caller_hears_the_greeting_when_the_main_voice_is_out_of_credits(
    store, monkeypatch
):
    ScriptedGemini().install(monkeypatch)
    business = load_business(DEFAULT_BUSINESS_FILE)
    tts = FallbackTTS(Voice(ERROR), Voice())

    async with VoiceCall(business, AsyncCalendar(store), scripted_llm(), tts=tts) as call:
        await call.wait_until_saying("Thanks for calling")
        await call.wait_for_quiet()

    assert tts.main.said == []
    assert tts.backup.said == [business.greeting]
