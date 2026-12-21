"""Waiting out the pauses in a phone number, an address or a code.

How Pipecat decides the caller has finished a turn (1.19 defaults): VAD
(Silero) reports the end of speech after 0.2 s of silence, the Smart Turn
model then judges from the audio whether the sentence sounds finished, and
the turn ends once it says "complete" and the final transcript is in.

Callers read numbers in groups: "five five five ... zero one four ... two two
three three", with a pause of half a second or more between groups. Smart Turn
often judges a group that ends in a falling tone as complete, so the turn ends
mid-number. In a live call (see the README), one number arrived as three turns;
each new group interrupted the reply Riley had started to the last one.

``DetailPauseStopStrategy`` is a second stop strategy next to Smart Turn. The
turn controller ends a turn only when every stop strategy agrees (Pipecat's
``StrategyMode.ALL``, the default), and speech clears the agreement so far. This
one agrees once the caller has been quiet for ``pause_secs``:

- 0 (most steps): it agrees as soon as VAD reports the end of speech, so it
  adds nothing to the usual turn-taking.
- ``detail_pause_secs`` (the steps that ask for a phone number, an address or a
  code): a 0.6 s pause between digit groups is no longer the end of the turn.
  The cost is that those turns end about a second later.

The flow marks those steps in each node's ``metadata``, and ``bot.py`` sets
``pause_secs`` when Flows reports a node entered (``on_node_entered``).
"""

from __future__ import annotations

import asyncio

from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_start import (
    BaseUserTurnStartStrategy,
    TranscriptionUserTurnStartStrategy,
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_stop import BaseUserTurnStopStrategy

# The node metadata key that asks for longer pauses in that step.
DETAIL_STEP = "collects_details"


class WordsUserTurnStartStrategy(TranscriptionUserTurnStartStrategy):
    """Starts a turn on a final transcript with words in it, when VAD missed the speech.

    WORKAROUND, still needed in Pipecat 1.19. Pipecat's default start strategies are VAD,
    plus ``TranscriptionUserTurnStartStrategy`` as a fallback for speech VAD
    missed. That fallback starts a turn on any transcript frame, interim or
    final, even one with no text, and the start interrupts whatever the bot
    is doing.

    Gemini's speech-to-text sends a phrase as several finals, and the last
    can arrive just after the turn ended
    (https://github.com/pipecat-ai/pipecat/issues/7306). In a live call here,
    a segment arriving 70 ms after "Hi, can I talk to a real person?" started a
    second turn that cancelled the reply. No words reached that turn, so it
    stayed open until the 5 s stop timeout and then ran the noise recovery:
    seven seconds before Riley answered.

    A late final with words still starts a turn here (its words are then
    added to what the caller said, as before); one without words, or an
    interim, no longer does. VAD still starts every turn it hears.
    """

    def __init__(self) -> None:
        super().__init__(use_interim=False)

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, TranscriptionFrame) and frame.text.strip():
            await self.report_user_turn_started()


def default_start_strategies() -> list[BaseUserTurnStartStrategy]:
    """VAD first, then a final transcript with words for speech VAD missed."""
    return [VADUserTurnStartStrategy(), WordsUserTurnStartStrategy()]


class DetailPauseStopStrategy(BaseUserTurnStopStrategy):
    """Agrees the user is done once they have been quiet for ``pause_secs``."""

    def __init__(self, pause_secs: float = 0.0) -> None:
        super().__init__()
        self.pause_secs = pause_secs
        self._timer: asyncio.Task | None = None

    @property
    def decision_scheduled(self) -> bool:
        # While the timer runs, Pipecat's user_turn_stop_timeout waits for it
        # instead of ending the turn on its own.
        return self._timer is not None and not self._timer.done()

    async def handle_user_turn_started(self) -> None:
        await self._cancel()

    async def handle_user_turn_stopped(self) -> None:
        await self._cancel()

    async def cleanup(self) -> None:
        await super().cleanup()
        await self._cancel()

    async def process_frame(self, frame: Frame) -> None:
        if isinstance(frame, VADUserStartedSpeakingFrame):
            # The caller went on: the pause was not the end.
            await self._cancel()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            await self._cancel()
            # VAD reports the stop after its own stop_secs of silence, so only
            # the rest of the pause is still to wait.
            wait = self.pause_secs - frame.stop_secs
            if wait <= 0:
                await self.report_user_turn_stopped()
            else:
                self._timer = self.task_manager.create_task(
                    self._agree_after(wait), f"{self}::pause"
                )

    async def _agree_after(self, wait: float) -> None:
        await asyncio.sleep(wait)
        self._timer = None
        await self.report_user_turn_stopped()

    async def _cancel(self) -> None:
        if self._timer is not None:
            timer, self._timer = self._timer, None
            await self.task_manager.cancel_task(timer)
