"""One question per reply: Riley asks, then stops and lets the caller answer.

The prompt asks for this, and models mostly do it. Not always: in simulated
calls on 2026-12-29, GPT-OSS asked for the phone number, answered itself
("Sure, my phone number is 5 5 5, 0 1 9 9"), and once asked for "the last two
digits" 34 sentences in a row, almost two minutes the caller had to sit through.

So whatever a reply says after its first question is dropped before the voice.
It isn't spoken, and it doesn't go into the conversation either, since that
keeps what was spoken. Tool calls in the same reply still run, and fixed speech
(the read-back, the greeting) isn't an LLM reply, so it is left alone.

A model can also stumble before it says what it means: live, "Good good ?I ...
... Good news, I have tomorrow between 8 and 10." So replies pass a sentence at a
time (the voice waits for whole sentences anyway), and a stumble is thrown away:
a question with a space before its mark, or dots with hardly a word in them.
"""

from __future__ import annotations

import re

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# The end of a sentence: a question mark, or other end marks before a space, so
# "$1.50" stays whole. Runs of dots end one too.
_SENTENCE = re.compile(r".*?(?:\?|[.!\u2026]+(?=\s))", re.DOTALL)


def is_stumble(sentence: str) -> bool:
    """Whether a "sentence" is a model stumbling, not something to say."""
    if re.search(r"\s\?$", sentence):
        return True
    dots = "..." in sentence or "\u2026" in sentence
    return dots and len(re.findall(r"\w+", sentence)) <= 1


class OneQuestion(FrameProcessor):
    """Sits between the LLM and the voice, and ends each reply at its first question."""

    def __init__(self) -> None:
        super().__init__()
        self._asked = False
        self._waiting = ""  # an unfinished sentence
        self._dropped = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMFullResponseStartFrame):
            self._asked, self._waiting, self._dropped = False, "", ""
        elif isinstance(frame, LLMTextFrame):
            self._waiting += frame.text
            frame.text = self._ready()
            if not frame.text:
                return
        elif isinstance(frame, LLMFullResponseEndFrame):
            rest = self._ready() + self._keep(self._waiting)
            self._waiting = ""
            if rest.strip():
                await self.push_frame(LLMTextFrame(rest), direction)
            if self._dropped.strip():
                logger.info(f"Dropped from a reply: {self._dropped.strip()[:200]!r}")
        await self.push_frame(frame, direction)

    def _ready(self) -> str:
        """The finished sentences so far that are to be said."""
        said = ""
        while match := _SENTENCE.match(self._waiting):
            self._waiting = self._waiting[match.end() :]
            said += self._keep(match.group(0))
        return said

    def _keep(self, sentence: str) -> str:
        if self._asked or is_stumble(sentence):
            self._dropped += sentence
            return ""
        self._asked = sentence.endswith("?")
        return sentence
