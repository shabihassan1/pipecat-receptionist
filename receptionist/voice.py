"""Keeping Riley's voice when the main one fails.

A text-to-speech service that is down, out of credits or misconfigured fails
quietly: Pipecat reports an error, the line is never spoken, and the caller
hears nothing for the rest of the call. Seen on 2026-12-29, when a Cartesia
account ran out of credits in the middle of a simulated call.

``FallbackTTS`` holds two voices, and uses the second once the first fails:

- A line counts as heard when its first audio arrives. If the main voice
  reports an error, or produces nothing for ``timeout_secs``, while a line is
  still unheard, the backup says that line and any after it, in order.
- The backup then keeps talking until the call ends. Going back and forth would
  sound like two people on the line. The next call starts with the main voice.
- An error that comes before Riley has said anything, such as a rejected key or
  no credits, switches at once, so the greeting isn't late.
- A line cut off after it started isn't said again: the caller heard part of it.
- One limit: if the main voice freezes on a line that can't be interrupted (the
  goodbye), the backup says it, but the call only hangs up once the frozen
  request gives up.

Pipecat's ``ServiceSwitcherStrategyFailover`` doesn't cover this. It switches
only when a service is written off for good, which running out of credits isn't,
and it doesn't repeat the lines that were lost.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, replace

from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    ManuallySwitchServiceFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
)
from pipecat.pipeline.service_switcher import ServiceSwitcher, ServiceSwitcherStrategyManual
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.tts_service import TTSService
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.text.transforms import TextTransform

# How long the main voice may take to start on a line. Streaming voices need a
# fraction of a second; the slowest, which make a sentence at a time, a few.
TIMEOUT_SECS = 6.0
# Errors that won't clear up during a call.
_HOPELESS = frozenset(
    {
        ErrorCategory.AUTHENTICATION,
        ErrorCategory.AUTHORIZATION,
        ErrorCategory.INVALID_REQUEST,
        ErrorCategory.QUOTA,
    }
)


@dataclass
class _Line:
    """Something for the voice to say: a fixed line, or an LLM reply."""

    speak: TTSSpeakFrame | None = None  # a fixed line
    text: str = ""  # an LLM reply, as far as it has come
    finished: bool = False

    @property
    def interruptible(self) -> bool:
        return self.speak is None or self.speak.interruptible


class FallbackTTS(ServiceSwitcher[ServiceSwitcherStrategyManual]):
    """Two voices: the main one, and one that takes over if it fails."""

    def __init__(
        self, main: TTSService, backup: TTSService, *, timeout_secs: float = TIMEOUT_SECS
    ) -> None:
        super().__init__([main, backup], ServiceSwitcherStrategyManual)
        self.main, self.backup = main, backup
        self.failed = False
        self._timeout_secs = timeout_secs
        self._unheard: deque[_Line] = deque()  # sent, not started on
        self._started: _Line | None = None  # started on, no audio yet
        self._reply: _Line | None = None  # the LLM reply coming in
        self._contexts: set[str] = set()  # the main voice's, to drop when it fails
        self._stop_main: int | None = None  # the frame that stops it, for it alone
        self._watchdog: asyncio.Task | None = None

    def add_text_transformer(self, transform: TextTransform) -> None:
        """Have both voices read text the same way (see ``TTSService``)."""
        self.main.add_text_transformer(transform)
        self.backup.add_text_transformer(transform)

    @property
    def _waiting(self) -> bool:
        return not self.failed and (self._started is not None or bool(self._unheard))

    async def cleanup(self) -> None:
        await self._watch(False)
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if direction == FrameDirection.DOWNSTREAM and not self.failed:
            await self._note(frame)
        await super().process_frame(frame, direction)

    async def _note(self, frame: Frame) -> None:
        """Keep track of what the main voice has been asked to say."""
        if isinstance(frame, InterruptionFrame):
            # The caller talked over her: those lines are not to be said, apart
            # from the ones that can't be interrupted.
            self._unheard = deque(line for line in self._unheard if not line.interruptible)
            if self._started and self._started.interruptible:
                self._started = None
            self._reply = None
            await self._watch(self._waiting)
        elif isinstance(frame, TTSSpeakFrame):
            self._unheard.append(_Line(speak=frame))
            await self._watch(True)
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._reply = _Line()
        elif isinstance(frame, LLMTextFrame) and self._reply:
            if not self._reply.text:
                self._unheard.append(self._reply)
                await self._watch(True)
            self._reply.text += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame) and self._reply:
            self._reply.finished = True
            self._reply = None
        elif isinstance(frame, EndFrame):
            # Hang up only once the last words are heard, or handed over: the
            # backup can't speak after the end.
            while self._waiting:
                await asyncio.sleep(0.02)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        if frame.id == self._stop_main:
            return
        if direction == FrameDirection.DOWNSTREAM:
            context_id = getattr(frame, "context_id", None)
            if self.failed:
                if context_id in self._contexts:
                    return  # the main voice, too late
            elif isinstance(frame, TTSStartedFrame | TTSAudioRawFrame):
                # The first sign of a line. Not every voice announces a start.
                if context_id not in self._contexts:
                    self._contexts.add(context_id)
                    if self._unheard and self._started is None:
                        self._started = self._unheard.popleft()
                if isinstance(frame, TTSAudioRawFrame):
                    self._started = None
                    await self._watch(self._waiting)
        elif isinstance(frame, ErrorFrame) and frame.processor is self.main and not frame.fatal:
            if self.failed:
                return
            if frame.category is not ErrorCategory.APPLICATION and (
                self._waiting or frame.category in _HOPELESS
            ):
                await self._fail(frame.error)
                return
        await super().push_frame(frame, direction)

    async def _watch(self, on: bool) -> None:
        """Start the wait for audio over, or stop waiting."""
        task, self._watchdog = self._watchdog, None
        if task and task is not asyncio.current_task():
            await self.cancel_task(task)
        if on:
            self._watchdog = self.create_task(self._give_up_waiting(), "voice_watchdog")

    async def _give_up_waiting(self) -> None:
        await asyncio.sleep(self._timeout_secs)
        if self._waiting:
            await self._fail(f"no audio for {self._timeout_secs:.0f}s")

    async def _fail(self, reason: str) -> None:
        """Switch to the backup voice, and have it say what wasn't heard."""
        lost = [line for line in (self._started, *self._unheard) if line]
        self.failed = True
        self._started, self._reply = None, None
        self._unheard.clear()
        await self._watch(False)
        logger.warning(
            f"{self.main.name} failed ({reason}); {self.backup.name} speaks for the rest of the "
            f"call, starting with {len(lost)} unheard line(s)"
        )
        await self.strategy.handle_frame(
            ManuallySwitchServiceFrame(service=self.backup), FrameDirection.DOWNSTREAM
        )
        # A voice that hangs would still hold up the end of the call: Pipecat
        # hangs up once both have finished.
        stop = InterruptionFrame()
        self._stop_main = stop.id
        await self.main.queue_frame(stop)
        for line in lost:
            if line.speak:
                again = replace(line.speak)
                again.interruptible = line.speak.interruptible  # replace() resets it
                await self.backup.queue_frame(again)
                continue
            await self.backup.queue_frame(LLMFullResponseStartFrame())
            await self.backup.queue_frame(LLMTextFrame(line.text))
            if line.finished:
                await self.backup.queue_frame(LLMFullResponseEndFrame())
