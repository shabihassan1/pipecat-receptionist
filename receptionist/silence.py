"""What Riley does when the caller goes quiet: ask, ask again, then hang up.

Pipecat's user aggregator already times the silence. Its ``UserIdleController``
(``pipecat/turns/user_idle_controller.py`` in 1.18) starts a timer when the bot
stops speaking and fires ``on_user_turn_idle`` once ``user_idle_timeout``
seconds pass with nobody speaking. It does not run while the bot speaks, while
the caller speaks, or while a tool call is in progress, and it starts again
each time the bot finishes speaking: after an LLM reply, after fixed speech,
and after "Are you still there?" itself.

So this class only decides what to say when it fires. Each "Are you still
there?" is fixed speech, which also starts the next wait. After the last one,
Riley says goodbye and ends the call. Anything the caller says (words the
speech-to-text recognized, not a cough) starts the count over.
"""

from __future__ import annotations

from loguru import logger
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator

from receptionist.business import SilenceRules
from receptionist.ending import CallEnd


class SilenceWatch:
    """Answers the user aggregator's idle events for one call."""

    def __init__(self, rules: SilenceRules, worker: PipelineWorker, call_end: CallEnd) -> None:
        self.rules = rules
        self._worker = worker
        self._call_end = call_end
        # "Are you still there?" asked since the caller last said something.
        self.asked = 0

    def attach(self, user_aggregator: LLMUserAggregator) -> None:
        @user_aggregator.event_handler("on_user_turn_idle")
        async def on_user_turn_idle(aggregator):
            await self.on_idle()

        @user_aggregator.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(aggregator, strategy, message):
            if message.content:
                self.asked = 0

    async def on_idle(self) -> None:
        if self._call_end.ending:
            return
        if self.asked < self.rules.times:
            self.asked += 1
            logger.info(f"The caller has been quiet; asking if they're there ({self.asked})")
            await self._worker.queue_frame(TTSSpeakFrame(self.rules.still_there))
            return
        await self._call_end.end(self._worker, [self.rules.goodbye], "silence")
