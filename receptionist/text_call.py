"""A call driven by typed turns instead of audio, for tests and the smoke test.

It runs the bot's real flow, tools, calendar and LLM (and optionally its TTS)
in a Pipecat pipeline, with no microphone and no speech-to-text. Each caller
turn goes into the context as text, and ``say`` waits until the bot has
finished answering it, including any tool calls and the steps they lead to.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.workers.runner import WorkerRunner

from receptionist.business import Business
from receptionist.calendar import AsyncCalendar
from receptionist.call import build_call
from receptionist.metrics import TTFBLogger
from receptionist.resilience import FallbackLLM, llm_services


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: Any = None
    # Seconds from the caller's turn to the call, and to its result.
    called_at: float = 0.0
    returned_at: float | None = None


@dataclass
class Turn:
    """What the bot did in answer to one caller turn."""

    caller: str
    reply: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    node: str | None = None
    # LLM requests made for this turn (one per tool round trip, plus the reply).
    llm_requests: int = 0
    # Time to first byte of each LLM request, in order.
    llm_ttfb: list[float] = field(default_factory=list)
    # Fixed words spoken uninterruptibly (the last words of a call).
    protected: list[str] = field(default_factory=list)
    first_text_secs: float | None = None
    first_audio_secs: float | None = None
    total_secs: float | None = None
    errors: list[str] = field(default_factory=list)


class _TurnWatcher(FrameProcessor):
    """Sits right after the LLM and records what it produces for the current turn.

    A turn is over when the LLM has spoken (a response with text), no
    response or tool call is still running, and nothing new starts within a
    short settle time: a tool's result can lead to another node, whose
    response starts a moment later.
    """

    def __init__(self, settle_secs: float) -> None:
        super().__init__()
        self._settle_secs = settle_secs
        self.turn: Turn | None = None
        self._started = 0.0
        self._responses = 0
        self._calls: dict[str, ToolCall] = {}
        self._response_had_text = False
        self._spoke = False
        self._changed = asyncio.Event()

    def begin(self, caller: str) -> Turn:
        self.turn = Turn(caller)
        self._started = time.perf_counter()
        self._spoke = False
        self._changed.set()
        return self.turn

    def elapsed(self) -> float:
        return time.perf_counter() - self._started

    def _busy(self) -> bool:
        return self._responses > 0 or any(c.returned_at is None for c in self._calls.values())

    async def wait(self, timeout: float) -> None:
        deadline = time.perf_counter() + timeout
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError
            self._changed.clear()
            if self._spoke and not self._busy():
                try:
                    await asyncio.wait_for(self._changed.wait(), self._settle_secs)
                except TimeoutError:
                    return  # quiet for the whole settle time: the turn is over
                continue
            await asyncio.wait_for(self._changed.wait(), remaining)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        turn = self.turn
        if turn is not None and direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._responses += 1
                self._response_had_text = False
                turn.llm_requests += 1
            elif isinstance(frame, LLMTextFrame):
                if turn.first_text_secs is None:
                    turn.first_text_secs = self.elapsed()
                turn.reply += frame.text
                self._response_had_text = True
            elif isinstance(frame, TTSSpeakFrame):
                # Fixed speech from the flow (a tts_say action), not from the LLM.
                if turn.first_text_secs is None:
                    turn.first_text_secs = self.elapsed()
                turn.reply += f"{frame.text} "
                if not frame.interruptible:
                    turn.protected.append(frame.text)
                self._spoke = True
            elif isinstance(frame, LLMFullResponseEndFrame):
                self._responses = max(0, self._responses - 1)
                self._spoke = self._spoke or self._response_had_text
            elif isinstance(frame, FunctionCallInProgressFrame):
                call = ToolCall(frame.function_name, dict(frame.arguments), None, self.elapsed())
                self._calls[frame.tool_call_id] = call
                turn.tool_calls.append(call)
            elif isinstance(frame, FunctionCallResultFrame):
                call = self._calls.get(frame.tool_call_id)
                if call is not None:
                    call.result = frame.result
                    call.returned_at = self.elapsed()
            elif isinstance(frame, TTSAudioRawFrame) and turn.first_audio_secs is None:
                turn.first_audio_secs = self.elapsed()
            elif isinstance(frame, ErrorFrame):
                turn.errors.append(str(frame.error))
            self._changed.set()
        await self.push_frame(frame, direction)


class SilentTTSService(TTSService):
    """A TTS that "speaks" every sentence instantly, as a moment of silence.

    It stands in for a real voice when none is wanted, so the pipeline behaves
    as in a call: the bot's replies and its fixed speech reach the context
    through the TTS, the same way they do in ``bot.py``.
    """

    def __init__(self) -> None:
        super().__init__(
            sample_rate=16000, settings=TTSSettings(model=None, voice=None, language=None)
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str):
        yield TTSAudioRawFrame(
            audio=bytes(320), sample_rate=16000, num_channels=1, context_id=context_id
        )


class _Passthrough(FrameProcessor):
    """Stands where the transport's input and output would be."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class TextCall:
    """One call to the receptionist, in text. Use ``async with``.

    The call is put together by ``build_call``, as in ``bot.py``, so the flow,
    the failure counting and the call ending are wired the same way. Only the
    transport is missing: caller turns go straight into the context.
    """

    def __init__(
        self,
        business: Business,
        calendar: AsyncCalendar,
        llm: LLMService | FallbackLLM,
        *,
        tts: TTSService | None = None,
        call_id: str | None = None,
        settle_secs: float = 0.5,
        turn_timeout_secs: float = 90.0,
    ) -> None:
        self.business = business
        self.calendar = calendar
        self.llm = llm
        self.call_id = call_id or uuid.uuid4().hex
        self.turns: list[Turn] = []
        self._turn_timeout_secs = turn_timeout_secs
        self._watcher = _TurnWatcher(settle_secs)
        # A real voice's first audio is timed by a second watcher after the TTS.
        self._audio_watcher = _TurnWatcher(settle_secs) if tts else None
        self.ttfb = TTFBLogger()
        self.call = build_call(
            business,
            calendar,
            self.call_id,
            llm=llm,
            tts=tts or SilentTTSService(),
            transport_input=_Passthrough(),
            transport_output=self._audio_watcher or _Passthrough(),
            after_llm=[self._watcher],
            # Text turns skip turn detection, so the Smart Turn model isn't loaded.
            stop_strategies=[SpeechTimeoutUserTurnStopStrategy()],
            observers=[self.ttfb],
            enable_rtvi=False,
        )
        self.flow = self.call.flow
        self.context = self.call.context
        self.worker = self.call.worker
        self.flow_manager = self.call.flow_manager
        self._runner = WorkerRunner(handle_sigint=False)
        self._run_task: asyncio.Task | None = None

    async def __aenter__(self) -> TextCall:
        await self._runner.add_workers(self.worker)
        self._run_task = asyncio.create_task(self._runner.run())
        # The bot speaks the greeting itself; here it just goes in the context.
        await self.worker.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "assistant", "content": self.business.greeting}],
                run_llm=False,
            )
        )
        await self.flow_manager.initialize(self.flow.triage_node())
        return self

    @property
    def ended(self) -> bool:
        """Whether Riley ended the call (a goodbye, a transfer)."""
        return self._run_task is not None and self._run_task.done()

    async def __aexit__(self, *exc_info) -> None:
        await self.calendar.release(self.call_id)
        if not self.ended:
            await self.worker.queue_frame(EndFrame())
        if self._run_task is not None:
            try:
                await asyncio.wait_for(self._run_task, timeout=10)
            except TimeoutError:
                await self._runner.cancel()

    @property
    def node(self) -> str | None:
        return self.flow_manager.current_node

    @property
    def state(self) -> dict[str, Any]:
        return self.flow_manager.state

    def _llm_ttfb(self) -> list[float]:
        # Each LLM service labels its own metrics, whichever of them answered.
        prefixes = tuple({type(service).__name__ for service in llm_services(self.llm)})
        return [value for name, value in self.ttfb.in_order if name.startswith(prefixes)]

    async def say(self, text: str) -> Turn:
        """Send one caller turn and wait until the bot has finished answering it."""
        ttfb_before = len(self._llm_ttfb())
        # The flow counts failed caller turns; the bot hears of each turn from the
        # user aggregator, which text turns skip.
        self.flow.caller_turn()
        turn = self._watcher.begin(text)
        if self._audio_watcher is not None:
            self._audio_watcher.begin(text)
        await self.worker.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
        )
        try:
            await self._watcher.wait(self._turn_timeout_secs)
        except TimeoutError:
            turn.errors.append(f"no complete reply within {self._turn_timeout_secs:.0f}s")
        turn.total_secs = self._watcher.elapsed()
        if self._audio_watcher is not None and self._audio_watcher.turn is not None:
            turn.first_audio_secs = self._audio_watcher.turn.first_audio_secs
        turn.llm_ttfb = self._llm_ttfb()[ttfb_before:]
        turn.node = self.node
        turn.reply = turn.reply.strip()
        self.turns.append(turn)
        return turn


def result_of(call: ToolCall) -> Any:
    """A tool call's result as a Python value (results may arrive as JSON text)."""
    if isinstance(call.result, str):
        try:
            return json.loads(call.result)
        except ValueError:
            return call.result
    return call.result
