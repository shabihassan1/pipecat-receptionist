"""One question per reply: Riley asks, then stops and lets the caller answer.

The prompt asks for this, and models mostly do it. Not always: in simulated
calls on 2026-12-29, GPT-OSS asked for the phone number, answered itself
("Sure, my phone number is 5 5 5, 0 1 9 9"), and once asked for "the last two
digits" 34 sentences in a row, almost two minutes the caller had to sit through.

So whatever a reply says after its first question is dropped before the voice.
It isn't spoken, and it doesn't go into the conversation either, since that
keeps what was spoken. Tool calls in the same reply still run, and fixed speech
(the read-back, the greeting) isn't an LLM reply, so it is left alone.
"""

from __future__ import annotations

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class OneQuestion(FrameProcessor):
    """Sits between the LLM and the voice, and ends each reply at its first question."""

    def __init__(self) -> None:
        super().__init__()
        self._asked = False
        self._dropped = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._asked, self._dropped = False, ""
        elif isinstance(frame, LLMTextFrame):
            if self._asked:
                self._dropped += frame.text
                return
            question, mark, rest = frame.text.partition("?")
            if mark:
                self._asked, self._dropped = True, rest
                frame.text = question + mark
        elif isinstance(frame, LLMFullResponseEndFrame) and self._dropped.strip():
            logger.info(f"Dropped after the question: {self._dropped.strip()[:200]!r}")
            self._dropped = ""
        await self.push_frame(frame, direction)
