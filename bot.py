"""Northside Plumbing's AI receptionist.

Run ``uv run bot.py`` and open http://localhost:7860/client to talk to it in
the browser over WebRTC.
"""

from __future__ import annotations

import sys
import uuid

from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.flows import FlowManager
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from receptionist.booking.flow import BookingFlow
from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar, SQLiteCalendarStore
from receptionist.config import ConfigError, load_settings
from receptionist.metrics import TTFBLogger
from receptionist.prompts import build_system_prompt
from receptionist.services import build_llm, build_stt, build_tts

load_dotenv(override=True)

# The browser only for now. Telephony transports come in phase 3.
transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    settings = load_settings()
    business = load_business(settings.business_file)
    logger.info(f"Starting receptionist for {business.name} with {settings!r}")

    # Every hold this call places is tagged with its id, so only this call
    # can confirm it.
    call_id = uuid.uuid4().hex
    calendar = AsyncCalendar(SQLiteCalendarStore(settings.booking_db, business.booking))
    flow = BookingFlow(business, calendar, call_id)

    stt = build_stt(settings)
    llm = build_llm(settings, build_system_prompt(business, calendar.now()))
    tts = build_tts(settings)

    context = LLMContext()
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )
    user_aggregator, assistant_aggregator = aggregators

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,  # VAD and turn detection live here
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        observers=[TTFBLogger()],
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    # The flow gives the LLM one step of the call at a time, with only that
    # step's tools. See receptionist/booking/flow.py.
    flow_manager = FlowManager(
        worker=worker,
        llm=llm,
        context_aggregator=aggregators,
        transport=transport,
        global_functions=flow.global_functions(),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Caller connected")
        # The greeting is fixed text, so it goes straight to TTS. The caller
        # hears it in about a second instead of waiting on the LLM, and it is
        # still added to the conversation context.
        await worker.queue_frames([TTSSpeakFrame(business.greeting)])
        # Triage waits for the caller: the greeting already asked how to help.
        await flow_manager.initialize(flow.triage_node())

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Caller disconnected")
        # A window this call was holding is free again now, not in five minutes.
        await calendar.release(call_id)
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point used by Pipecat's development runner."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    # Fail before the server starts, not when the first caller connects.
    try:
        startup_settings = load_settings()
        startup_business = load_business(startup_settings.business_file)
        # Create the calendar now, so a bad path fails before the first call.
        SQLiteCalendarStore(startup_settings.booking_db, startup_business.booking)
    except ConfigError as e:
        sys.exit(f"Configuration error: {e}")
    if startup_settings.tts_provider == "piper":
        # Download the local voice model now, not during the first call.
        build_tts(startup_settings)

    # The dev runner prints a Unicode banner. On Windows, output redirected to a
    # file or pipe defaults to cp1252 and the banner would crash the server.
    for stream in (sys.stdout, sys.stderr):
        if stream.encoding and stream.encoding.lower() != "utf-8":
            stream.reconfigure(encoding="utf-8")

    from pipecat.runner.run import main

    main()
