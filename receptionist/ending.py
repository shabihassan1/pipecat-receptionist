"""Ending a call: the last words are spoken in full, then the pipeline ends.

Riley ends a call in three ways: the caller says goodbye, the caller has said
nothing for too long, or the caller is handed over to a person (in the browser
demo the call ends there). All three go through ``CallEnd.end``:

1. The caller's audio is muted from that moment. Their speech can no longer
   start a turn, so it can't interrupt the last words or run the LLM again
   while the call is closing.
2. The last words are queued as ``TTSSpeakFrame``\\s marked uninterruptible
   (``frame.interruptible = False``, Pipecat 1.18). An interruption, if one
   still came from somewhere, would not drop them from a queue or cut them off.
3. An ``EndFrame`` follows. It travels behind the words, so the output
   transport plays them before it stops, and the WebRTC transport then
   disconnects the browser.

The mute alone would keep the caller from interrupting in the browser. The
uninterruptible frames matter on a phone line too, where Pipecat's websocket
transports also clear the provider's audio buffer on an interruption
(https://github.com/pipecat-ai/pipecat/issues/7127, for phase 3).
"""

from __future__ import annotations

from loguru import logger
from pipecat.frames.frames import EndFrame, Frame, TTSSpeakFrame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.turns.user_mute import BaseUserMuteStrategy


def protected_speech(text: str) -> TTSSpeakFrame:
    """Fixed words that an interruption can't cut off."""
    frame = TTSSpeakFrame(text)
    frame.interruptible = False
    return frame


class CallEnd(BaseUserMuteStrategy):
    """Ends the call, and mutes the caller once it is ending.

    It is a user mute strategy, so the user aggregator asks it about every
    frame from the caller; once the call is ending, the answer is "muted".
    """

    def __init__(self) -> None:
        super().__init__()
        # Why the call is ending ("goodbye", "silence", "transfer"), once it is.
        self.reason: str | None = None

    @property
    def ending(self) -> bool:
        return self.reason is not None

    async def process_frame(self, frame: Frame) -> bool:
        return self.ending

    async def end(self, worker: PipelineWorker, lines: list[str], reason: str) -> None:
        """Say ``lines`` in full, then end the pipeline. Only the first call counts."""
        if self.ending:
            return
        self.reason = reason
        logger.info(f"Ending the call ({reason})")
        await worker.queue_frames([*(protected_speech(line) for line in lines), EndFrame()])
