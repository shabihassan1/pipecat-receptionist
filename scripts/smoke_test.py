"""Headless smoke test: one text turn through the real LLM and TTS, no microphone.

    uv run scripts/smoke_test.py                  # provider from LLM_PROVIDER
    uv run scripts/smoke_test.py --provider groq  # needs GROQ_API_KEY
    uv run scripts/smoke_test.py --fallback groq  # Groq answers if Gemini fails
    uv run scripts/smoke_test.py --tts piper      # local TTS, no quota
    uv run scripts/smoke_test.py --provider openai --tts openai  # needs OPENAI_API_KEY
    uv run scripts/smoke_test.py --question "Do you serve Elm Grove?"

Prints the reply, whether TTS produced audio, and each service's time to first
byte. Transient failures (for example 503 "high demand" on the free tier) are
retried with exponential backoff, and every attempt is reported.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.workers.runner import WorkerRunner

from receptionist.business import load_business
from receptionist.config import (
    SUPPORTED_LLM_PROVIDERS,
    SUPPORTED_TTS_PROVIDERS,
    ConfigError,
    Settings,
    load_settings,
)
from receptionist.console import use_utf8_output
from receptionist.metrics import TTFBLogger
from receptionist.prompts import build_system_prompt
from receptionist.services import build_llm, build_tts

TURN_TIMEOUT_SECS = 60.0


@dataclass
class TurnResult:
    started_at: float = 0.0
    spoken: list[str] = field(default_factory=list)
    audio_frames: int = 0
    audio_secs: float = 0.0
    llm_first_text_secs: float | None = None
    tts_first_audio_secs: float | None = None
    total_secs: float | None = None
    llm_ttfb: float | None = None
    tts_ttfb: float | None = None
    answered_by: str | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def reply(self) -> str:
        return " ".join(part.strip() for part in self.spoken)

    @property
    def ok(self) -> bool:
        return bool(self.reply) and self.audio_frames > 0 and not self.errors

    def elapsed(self) -> float:
        return time.perf_counter() - self.started_at


class TurnCollector(FrameProcessor):
    """Sink after TTS: records the spoken text and audio, and when the turn ends.

    TTS consumes the LLM's text and re-emits it as ``TTSTextFrame``s as each
    sentence is spoken. The turn is over once the LLM response has ended and
    TTS has stopped; Pipecat may deliver those two in either order.
    """

    def __init__(self, result: TurnResult) -> None:
        super().__init__()
        self._result = result
        self._llm_done = False
        self._tts_speaking = False
        self.done = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        r = self._result
        if isinstance(frame, TTSTextFrame):
            r.spoken.append(frame.text)
        elif isinstance(frame, TTSAudioRawFrame):
            if r.tts_first_audio_secs is None:
                r.tts_first_audio_secs = r.elapsed()
            r.audio_frames += 1
            r.audio_secs += len(frame.audio) / (2 * frame.sample_rate * frame.num_channels)
        elif isinstance(frame, TTSStartedFrame):
            self._tts_speaking = True
        elif isinstance(frame, TTSStoppedFrame):
            self._tts_speaking = False
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._llm_done = True

        if self._llm_done and not self._tts_speaking and not self.done.is_set():
            r.total_secs = r.elapsed()
            self.done.set()
        await self.push_frame(frame, direction)


class TurnObserver(BaseObserver):
    """Watches the whole pipeline for the LLM's first token and for errors."""

    def __init__(self, result: TurnResult, done: asyncio.Event) -> None:
        super().__init__(observe_every_push=False)
        self._result = result
        self._done = done

    async def on_push_frame(self, data: FramePushed) -> None:
        r = self._result
        if isinstance(data.frame, LLMTextFrame) and r.llm_first_text_secs is None:
            r.llm_first_text_secs = r.elapsed()
        elif isinstance(data.frame, ErrorFrame):
            r.errors.append(f"{data.source}: {data.frame.error}")
            # An LLM that fails after its first sentence still ends the reply
            # there, so keep collecting that turn. An error that reaches here
            # before any words means no LLM could answer; any other ends it too.
            if not (isinstance(data.source, LLMService) and r.llm_first_text_secs is not None):
                self._done.set()


def resolve_settings(
    provider: str | None, tts: str | None, fallback: str | None = None
) -> Settings:
    """Settings from the environment, with the command line's providers in place of its own.

    Goes through ``load_settings`` so a missing key for the chosen provider is
    reported the same way the bot reports it.
    """
    env = dict(os.environ)
    if provider:
        env["LLM_PROVIDER"] = provider
    if tts:
        env["TTS_PROVIDER"] = tts
    if fallback is not None:
        # "none" turns off a fallback set in the environment.
        env["LLM_FALLBACK_PROVIDER"] = "" if fallback == "none" else fallback
    return load_settings(env)


async def run_turn(question: str, settings: Settings) -> TurnResult:
    business = load_business(settings.business_file)

    llm = build_llm(settings, build_system_prompt(business, datetime.now(UTC)))
    tts = build_tts(settings)
    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)

    result = TurnResult()
    collector = TurnCollector(result)
    ttfb = TTFBLogger()

    worker = PipelineWorker(
        Pipeline([user_aggregator, llm, tts, collector, assistant_aggregator]),
        params=PipelineParams(enable_metrics=True),
        observers=[ttfb, TurnObserver(result, collector.done)],
        enable_rtvi=False,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run_task = asyncio.create_task(runner.run())

    # Time from here, so service start-up is not counted against the turn.
    result.started_at = time.perf_counter()
    await worker.queue_frames(
        [LLMMessagesAppendFrame(messages=[{"role": "user", "content": question}], run_llm=True)]
    )
    try:
        await asyncio.wait_for(collector.done.wait(), timeout=TURN_TIMEOUT_SECS)
    except TimeoutError:
        result.errors.append(f"no complete reply within {TURN_TIMEOUT_SECS:.0f}s")

    if result.errors:
        await runner.cancel()
    else:
        await worker.queue_frame(EndFrame())
    await run_task

    result.answered_by = llm.last_reply_model
    # A failed request still stops the TTFB timer, so only trust it on success,
    # and only the timer of the LLM that answered.
    if result.ok and llm.last_reply_llm is not None:
        result.llm_ttfb = ttfb.first(llm.last_reply_llm.name)
        result.tts_ttfb = ttfb.first(type(tts).__name__)
    return result


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def report(result: TurnResult, settings: Settings) -> None:
    print()
    chain = ", then ".join(f"{provider} ({model})" for provider, model in settings.llm_chain)
    print(f"LLM:               {chain}")
    if result.answered_by and result.answered_by != settings.llm_model:
        print(f"Answered by:       {result.answered_by} (fallback, the main LLM failed)")
    print(f"TTS:               {settings.tts_provider} ({settings.tts_voice})")
    print(f"Reply:             {result.reply or '(none)'}")
    print(
        f"TTS audio:         {'yes' if result.audio_frames else 'NO'} "
        f"({result.audio_frames} frames, {result.audio_secs:.1f}s of speech)"
    )
    print(f"LLM TTFB:          {_fmt(result.llm_ttfb)}  (Pipecat metric)")
    print(f"TTS TTFB:          {_fmt(result.tts_ttfb)}  (Pipecat metric, first sentence)")
    print(f"First LLM text:    {_fmt(result.llm_first_text_secs)}  (wall clock from request)")
    print(f"First TTS audio:   {_fmt(result.tts_first_audio_secs)}  (wall clock from request)")
    print(f"Turn complete:     {_fmt(result.total_secs)}")
    for error in result.errors:
        print(f"Error:             {error}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=SUPPORTED_LLM_PROVIDERS, default=None)
    parser.add_argument("--tts", choices=SUPPORTED_TTS_PROVIDERS, default=None)
    parser.add_argument(
        "--fallback",
        choices=(*SUPPORTED_LLM_PROVIDERS, "none"),
        default=None,
        help="LLM provider to ask when the main one fails (default: LLM_FALLBACK_PROVIDER)",
    )
    parser.add_argument("--question", default="What are your hours?")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--verbose", action="store_true", help="show Pipecat debug logs")
    args = parser.parse_args()

    # Model replies can hold characters cp1252 lacks; see receptionist/console.py.
    use_utf8_output()
    load_dotenv(override=True)
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.verbose else "INFO")

    try:
        settings = resolve_settings(args.provider, args.tts, args.fallback)
    except ConfigError as e:
        print(f"Configuration error: {e}")
        return 2
    print(f"Question: {args.question!r}")

    backoff = 2.0
    for attempt in range(1, args.attempts + 1):
        print(f"\nAttempt {attempt} of {args.attempts}")
        result = await run_turn(args.question, settings)
        report(result, settings)
        if result.ok:
            return 0
        if attempt < args.attempts:
            print(f"Retrying in {backoff:.0f}s")
            await asyncio.sleep(backoff)
            backoff *= 2
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
