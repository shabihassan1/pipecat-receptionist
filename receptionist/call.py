"""One call, put together: the pipeline, the flow, and the real-call behavior.

``bot.py`` builds a call around the browser transport; the tests build the
same call around a fake transport, so they exercise this exact wiring::

    transport in → STT → user aggregator → LLM → TTS → transport out → assistant aggregator
                         (turns, idle,
                          noise, mute)

Most of phase 2 lives in the user aggregator's settings
(``LLMUserAggregatorParams``), which decide when the caller's turn starts and
ends and what happens around it:

- ``user_idle_timeout`` and ``on_user_turn_idle``: silence (``silence.py``).
- ``empty_user_turn``: a cough or noise that cut Riley off (below).
- ``user_mute_strategies``: the caller is muted while the call ends (``ending.py``).
- ``user_turn_strategies``: Smart Turn, plus longer pauses while the caller
  gives a phone number, an address or a code (``turns.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

from loguru import logger
from pipecat.audio.vad.vad_analyzer import VADAnalyzer
from pipecat.flows import FlowManager, NodeEntered
from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.observers.base_observer import BaseObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_transport import BaseTransport
from pipecat.turns.empty_user_turn import EmptyUserTurnConfig
from pipecat.turns.user_start import BaseUserTurnStartStrategy
from pipecat.turns.user_stop import BaseUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import (
    UserTurnStrategies,
    default_user_turn_stop_strategies,
)

from receptionist.booking.flow import BookingFlow
from receptionist.booking.speech import own_numbers_right
from receptionist.business import Business
from receptionist.calendar import AsyncCalendar
from receptionist.ending import CallEnd
from receptionist.replies import OneQuestion
from receptionist.resilience import FALLBACK_APOLOGY, FallbackLLM, llm_services
from receptionist.silence import SilenceWatch
from receptionist.turns import DETAIL_STEP, DetailPauseStopStrategy, default_start_strategies
from receptionist.voice import FallbackTTS

# What the LLM is told when a sound with no words (a cough, a door, a word the
# speech-to-text couldn't make out) cut Riley off. Pipecat's own default asks
# the caller to repeat; this one also has Riley finish what she was saying,
# since a cough usually wasn't meant to stop her. Fixed words matter most: the
# read-back and the "just to confirm" questions are quoted in the step's
# instructions, so Riley can say them again exactly.
INTERRUPTED_BY_NOISE = (
    "A sound with no words just cut off what you were saying: probably a cough or "
    "background noise. The conversation only includes the part the caller heard, which "
    "may be none of it. Pick up where you were cut off in one short sentence, and end with "
    "your question if you had one. If the instructions quote words you just said to the "
    "caller, say those words again exactly. Don't mention the noise."
)


# How long a caller turn with no words in it stays open before Pipecat ends
# it (its user_turn_stop_timeout, 5 s by default). A cough opens such a turn,
# and so can a stray transcript; the noise recovery only runs once it ends.
# Speech, a transcript or a pending end-of-turn decision keeps a turn open,
# so this doesn't cut off a caller who is still talking.
USER_TURN_STOP_TIMEOUT_SECS = 2.5


@dataclass
class Call:
    """The parts of one call that the bot and the tests need to reach."""

    business: Business
    worker: PipelineWorker
    flow: BookingFlow
    flow_manager: FlowManager
    context: LLMContext
    user_aggregator: LLMUserAggregator
    call_end: CallEnd
    silence: SilenceWatch
    detail_pauses: DetailPauseStopStrategy

    async def start(self) -> None:
        """Greet the caller and start the flow at triage.

        The greeting is fixed text, so it goes straight to TTS. The caller hears
        it in about a second instead of waiting on the LLM, and it is still
        added to the conversation context. Triage then waits for the caller.
        """
        await self.worker.queue_frames([TTSSpeakFrame(self.business.greeting)])
        await self.flow_manager.initialize(self.flow.triage_node())


def build_call(
    business: Business,
    calendar: AsyncCalendar,
    call_id: str,
    *,
    llm: LLMService | FallbackLLM,
    tts: TTSService | FallbackTTS,
    transport_input: FrameProcessor,
    transport_output: FrameProcessor,
    stt: FrameProcessor | None = None,
    transport: BaseTransport | None = None,
    vad_analyzer: VADAnalyzer | None = None,
    start_strategies: list[BaseUserTurnStartStrategy] | None = None,
    stop_strategies: list[BaseUserTurnStopStrategy] | None = None,
    user_turn_stop_timeout: float = USER_TURN_STOP_TIMEOUT_SECS,
    observers: list[BaseObserver] | None = None,
    pipeline_idle_timeout_secs: float | None = None,
    enable_rtvi: bool = True,
    after_llm: list[FrameProcessor] | None = None,
    after_output: list[FrameProcessor] | None = None,
) -> Call:
    """Put one call together. Start it with ``Call.start`` once the caller is connected.

    ``stop_strategies`` defaults to Pipecat's own (Smart Turn); the strategy
    that waits out pauses in details is always added. ``start_strategies``
    defaults to VAD, plus a final transcript with words when VAD missed the
    speech (see ``WordsUserTurnStartStrategy``).
    ``after_llm`` and ``after_output`` let the test harnesses watch what the
    LLM produces and what the caller hears.
    """
    rules = business.calls
    call_end = CallEnd()
    flow = BookingFlow(business, calendar, call_id, call_end)
    detail_pauses = DetailPauseStopStrategy()

    context = LLMContext()
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer,
            user_turn_strategies=UserTurnStrategies(
                start=start_strategies or default_start_strategies(),
                stop=[*(stop_strategies or default_user_turn_stop_strategies()), detail_pauses],
            ),
            user_turn_stop_timeout=user_turn_stop_timeout,
            user_idle_timeout=rules.silence.ask_after_secs,
            empty_user_turn=EmptyUserTurnConfig(interrupted_prompt=INTERRUPTED_BY_NOISE),
            user_mute_strategies=[call_end],
        ),
    )
    user_aggregator, assistant_aggregator = aggregators

    processors = [transport_input, stt, user_aggregator, llm, *(after_llm or [])]
    processors += [OneQuestion(), tts]
    processors += [transport_output, *(after_output or [])]
    pipeline = Pipeline([p for p in processors if p is not None] + [assistant_aggregator])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=observers or [],
        idle_timeout_secs=pipeline_idle_timeout_secs,
        enable_rtvi=enable_rtvi,
    )

    # The flow gives the LLM one step of the call at a time, with only that
    # step's tools. See receptionist/booking/flow.py.
    flow_manager = FlowManager(
        worker=worker,
        llm=llm,
        context_aggregator=aggregators,
        transport=transport,
        global_functions=flow.global_functions(),
    )

    tts.add_text_transformer(
        own_numbers_right(
            business.phone,
            rules.transfer.number,
            said_by_caller=lambda digits: flow.caller_gave_number(digits, flow_manager),
        )
    )

    async def note_reply_words(service, frame):
        # Whether the model's current reply has words in it, for the tool
        # handlers (see BookingFlow._stay). This event runs inside the LLM
        # service's own push, so the flag is set before any tool call of the
        # reply runs. A reply that failed before its first sentence was never
        # pushed, so it doesn't count.
        if isinstance(frame, LLMFullResponseStartFrame):
            flow.model_spoke = False
        elif isinstance(frame, LLMTextFrame) and frame.text.strip():
            flow.model_spoke = True

    async def note_request(service, frame):
        # A new request has said nothing yet. Its start frame is held back with
        # its first sentence, and never pushed if the request fails.
        if isinstance(frame, LLMContextFrame):
            flow.model_spoke = False

    services = llm_services(llm)
    for service in services:
        service.add_event_handler("on_before_process_frame", note_request)
        service.add_event_handler("on_before_push_frame", note_reply_words)

    silence = SilenceWatch(rules.silence, worker, call_end)
    silence.attach(user_aggregator)

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        # A caller turn with words in it: the flow counts failed turns per turn.
        if message.content:
            logger.debug(f"Caller said: {message.content!r}")
            flow.caller_turn()

    @flow_manager.event_handler("on_node_entered")
    async def on_node_entered(flow_manager, entered: NodeEntered):
        collects_details = bool((entered.metadata or {}).get(DETAIL_STEP))
        detail_pauses.pause_secs = rules.detail_pause_secs if collects_details else 0.0
        logger.debug(f"Node {entered.node}: end-of-turn pause {detail_pauses.pause_secs}s")

    async def hand_over():
        node = await flow.transfer(flow_manager, "the AI receptionist kept failing")
        await flow_manager.set_node_from_config(node)

    @worker.event_handler("on_pipeline_error")
    async def on_llm_error(worker, frame: ErrorFrame):
        """Never leave the caller in silence when no LLM could answer.

        Pipecat's LLM services report a failed request (a 429, a server
        error, a timeout) as an ErrorFrame and say nothing. FallbackLLM asks
        the next LLM first (see receptionist/resilience.py); the error only
        gets here when none is left. With no speech, the silence timer doesn't
        start either, so the caller would wait until they spoke again. If the
        reply had said nothing yet, Riley says a fixed apology, or on the
        second failed turn in a row hands over to a person.
        """
        if frame.processor is not llm and frame.processor not in services:
            return
        if call_end.ending or flow.model_spoke:
            return
        logger.warning(f"No LLM could answer: {frame.error}")
        if flow.note_failure("no LLM could answer"):
            llm.create_task(hand_over(), "hand_over")
        else:
            await worker.queue_frame(TTSSpeakFrame(FALLBACK_APOLOGY))

    return Call(
        business=business,
        worker=worker,
        flow=flow,
        flow_manager=flow_manager,
        context=context,
        user_aggregator=user_aggregator,
        call_end=call_end,
        silence=silence,
        detail_pauses=detail_pauses,
    )
