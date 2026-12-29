"""A call with timed audio and turn-taking, but no microphone, speaker or key.

``TextCall`` puts caller turns straight into the context. Silence, noise and
barge-in need more: the user aggregator has to see speech start and stop, and
the bot has to be heard speaking for a while. So here:

- the caller is VAD and transcript frames, as an STT would send them;
- the TTS turns each sentence into silent audio as long as it would take to
  say (``SECS_PER_WORD``);
- a real ``BaseOutputTransport`` plays that audio in real time, so Pipecat
  itself reports ``BotStartedSpeaking`` and ``BotStoppedSpeaking`` and handles
  interruptions, exactly as in a call.

Everything else is the bot's own: ``build_call`` with the flow, the user
aggregator's idle and empty-turn settings, the mute while the call ends, and
the scripted Gemini model behind the real Gemini service.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, replace

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
    UserTurnIdleFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.workers.runner import WorkerRunner

from receptionist.business import Business
from receptionist.calendar import AsyncCalendar
from receptionist.call import Call, build_call

SAMPLE_RATE = 16000
# How long the silent voice takes per word: fast, so the tests are quick, but
# long enough that the caller can talk over a sentence.
SECS_PER_WORD = 0.05


class TimedSilentTTS(TTSService):
    """Speaks each sentence as silence as long as the sentence."""

    def __init__(self) -> None:
        super().__init__(
            sample_rate=SAMPLE_RATE,
            settings=TTSSettings(model=None, voice=None, language=None),
            # Report the end of speech soon after the last audio, as a
            # streaming TTS does, instead of after Pipecat's 3 s default.
            push_stop_frames=True,
            stop_frame_timeout_s=0.1,
        )

    def can_generate_metrics(self) -> bool:
        return False

    async def run_tts(self, text: str, context_id: str):
        secs = max(0.1, SECS_PER_WORD * len(text.split()))
        # Non-zero samples: the output transport treats all-zero audio as silence.
        audio = b"\x01\x00" * int(SAMPLE_RATE * secs)
        yield TTSAudioRawFrame(
            audio=audio, sample_rate=SAMPLE_RATE, num_channels=1, context_id=context_id
        )


class RealTimeOutput(BaseOutputTransport):
    """An output transport whose "speaker" takes as long as the audio lasts."""

    def __init__(self) -> None:
        super().__init__(TransportParams(audio_out_enabled=True, audio_out_sample_rate=SAMPLE_RATE))

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if not isinstance(frame, OutputAudioRawFrame):
            return False
        await asyncio.sleep(len(frame.audio) / (2 * frame.sample_rate))
        return True


class _Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@dataclass
class Event:
    at: float
    kind: str
    text: str = ""
    interruptible: bool = True


class Recorder(FrameProcessor):
    """Sits right after the output transport and notes what the caller heard."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[Event] = []
        self._started = time.monotonic()

    def note(self, kind: str, text: str = "", interruptible: bool = True) -> None:
        self.events.append(Event(time.monotonic() - self._started, kind, text, interruptible))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self.note("bot started")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self.note("bot stopped")
        elif isinstance(frame, TTSTextFrame):
            self.note("said", frame.text, frame.interruptible)
        elif isinstance(frame, InterruptionFrame):
            self.note("interrupted")
        elif isinstance(frame, EndFrame):
            self.note("ended")
        await self.push_frame(frame, direction)


class _TapBeforeTTS(FrameProcessor):
    """Notes fixed speech and idle events as they pass, before the TTS."""

    def __init__(self, recorder: Recorder) -> None:
        super().__init__()
        self._recorder = recorder

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame):
            self._recorder.note("fixed speech", frame.text, frame.interruptible)
        elif isinstance(frame, UserTurnIdleFrame) and direction == FrameDirection.DOWNSTREAM:
            self._recorder.note("idle")
        await self.push_frame(frame, direction)


def quick_silence(business: Business, ask_after_secs: float = 1.0) -> Business:
    """The business with a short silence timeout, so tests needn't wait 8 s."""
    calls = business.calls
    silence = replace(calls.silence, ask_after_secs=ask_after_secs)
    return replace(business, calls=replace(calls, silence=silence))


class VoiceCall:
    """One call with timed speech. Use ``async with``."""

    def __init__(self, business: Business, calendar: AsyncCalendar, llm, tts=None) -> None:
        self.recorder = Recorder()
        self.call: Call = build_call(
            business,
            calendar,
            uuid.uuid4().hex,
            llm=llm,
            tts=tts or TimedSilentTTS(),
            transport_input=_Passthrough(),
            transport_output=RealTimeOutput(),
            after_llm=[_TapBeforeTTS(self.recorder)],
            after_output=[self.recorder],
            stop_strategies=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.1)],
            # A turn with no transcript (a cough) ends after this long.
            user_turn_stop_timeout=0.5,
            enable_rtvi=False,
        )
        self._runner = WorkerRunner(handle_sigint=False)
        self._run: asyncio.Task | None = None

    @property
    def events(self) -> list[Event]:
        return self.recorder.events

    def said(self) -> list[str]:
        """Everything the caller heard, sentence by sentence."""
        return [e.text for e in self.events if e.kind == "said"]

    def heard(self) -> str:
        """Everything the caller heard, as one string."""
        return " ".join(self.said())

    @property
    def ended(self) -> bool:
        return self._run is not None and self._run.done()

    async def __aenter__(self) -> VoiceCall:
        await self._runner.add_workers(self.call.worker)
        self._run = asyncio.create_task(self._runner.run())
        await self.call.start()
        return self

    async def __aexit__(self, *exc_info) -> None:
        if not self.ended:
            await self.call.worker.queue_frame(EndFrame())
        try:
            await asyncio.wait_for(self._run, timeout=10)
        except TimeoutError:
            await self._runner.cancel()

    async def wait_until(self, predicate, timeout: float = 10.0) -> None:
        """Wait until ``predicate()`` holds, checking every 20 ms."""
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out; events so far: {self.events}")
            await asyncio.sleep(0.02)

    @property
    def speaking(self) -> bool:
        """Whether the bot is speaking: it started and hasn't stopped since."""
        turns = [e.kind for e in self.events if e.kind in ("bot started", "bot stopped")]
        return bool(turns) and turns[-1] == "bot started"

    async def wait_for_quiet(self, timeout: float = 10.0) -> None:
        """Wait until the bot has spoken and stopped again."""
        await self.wait_until(lambda: self.events and not self.speaking, timeout)

    async def wait_until_saying(self, start: str, timeout: float = 10.0) -> None:
        """Wait until the caller hears a sentence that starts with ``start``."""
        await self.wait_until(lambda: any(s.startswith(start) for s in self.said()), timeout)

    async def speak(self, text: str, secs: float = 0.3) -> None:
        """The caller says ``text``: speech starts, the transcript arrives, speech stops."""
        await self.call.worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(secs)
        await self.call.worker.queue_frames(
            [
                TranscriptionFrame(text, "caller", "", finalized=True),
                VADUserStoppedSpeakingFrame(stop_secs=0.2),
            ]
        )

    async def late_transcript(self, frame: Frame) -> None:
        """A transcript frame arriving on its own, after the turn it belongs to."""
        await self.call.worker.queue_frame(frame)

    async def noise(self, secs: float = 0.2) -> None:
        """A cough: voice activity, and no words."""
        await self.call.worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(secs)
        await self.call.worker.queue_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
