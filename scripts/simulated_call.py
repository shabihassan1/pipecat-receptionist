"""A whole voice call with no microphone: a simulated caller phones the real bot.

The caller is a local Piper voice. It listens for what Riley asks, answers it,
pauses in the middle of a phone number, and talks over Riley once. Its audio
goes through the bot's own pipeline in real time: the speech-to-text, LLM and
voice from your .env, with the same turn-taking as a browser call. It costs
what a real call costs. The booking goes into a throwaway calendar.

    uv run python scripts/simulated_call.py --out call

writes ``call.wav`` (caller on the left, Riley on the right) and ``call.json``
(who said what, when, and how long each reply took).

A booking call needs more tokens a minute than Groq's free tier gives. With
``--pace 25`` the caller waits that long between lines, so the limit refills.
That waiting is cut from the recording; Riley's own reply times never are.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
import wave
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.piper.tts import PIPER_CACHE_DIR
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner
from piper_tts import PiperVoice
from piper_tts.download_voices import download_voice

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar, SQLiteCalendarStore
from receptionist.call import build_call
from receptionist.config import load_settings
from receptionist.console import use_utf8_output
from receptionist.metrics import TTFBLogger
from receptionist.prompts import build_system_prompt
from receptionist.services import build_llm, build_stt, build_tts

RATE = 16000  # the caller's audio, as the bot's pipeline takes it
OUT_RATE = 24000  # Riley's audio, and the recording
FRAME_SECS = 0.02
# How long the caller waits after Riley stops before answering.
THINK_SECS = 0.7
PAUSE = object()  # a pause inside a line, as people make in phone numbers
PAUSE_SECS = 0.6

NAME = ["Dana Miller."]
PHONE = ["Five five five,", PAUSE, "zero one four,", PAUSE, "two two three three."]
ADDRESS = ["Twelve Alder Way, in Brookfield."]


@dataclass
class Line:
    who: str
    text: str
    start: float
    end: float = 0.0


class Caller:
    """What the caller says next, given what Riley just said."""

    def __init__(self) -> None:
        self.last: list = []
        self.interrupted = False
        self.done = False

    def interruption(self, heard: str) -> list | None:
        """Something to say over Riley: once, while she offers times."""
        if not self.interrupted and "between" in heard.lower() and "read" not in heard.lower():
            self.interrupted = True
            return ["Sorry, quick question. What's your phone number?"]
        return None

    def answer(self, heard: str) -> list | None:
        text = heard.lower()

        def said(*phrases: str) -> bool:
            return any(p in text for p in phrases)

        if said("please hold", "goodbye", "bye", "have a great", "have a good"):
            self.done = True
            return None
        if said("trouble on my end", "say that once more", "didn't catch", "still there"):
            return self.last or ["Yes, I'm here."]
        if said("how can i help"):
            line = ["Hi, my kitchen sink is leaking. Can someone come tomorrow morning?"]
        elif said("read that back", "is that all", "all correct", "is that right"):
            line = ["Yes, that's all correct."]
        elif said("confirmation code", "you're booked", "you're all set", "is booked"):
            line = ["Great, thank you. That's everything, bye!"]
        elif said("our number", "our phone", "you can reach us", "number is"):
            line = ["Thanks. And the first time works for me, please."]
        elif said("anything else"):
            line = ["No, that's everything, thanks. Bye!"]
        elif said("your name", "full name"):
            line = NAME
        elif said("address"):
            line = ADDRESS
        elif said("phone number", "your number", "number to reach", "digit"):
            line = PHONE
        elif said("between", "which", "work for you", "prefer", "morning", "window"):
            line = ["Tomorrow morning, please." if said("tomorrow") else "The first one, please."]
        else:
            line = ["Sorry, could you say that again?"]
        self.last = line
        return line


class CallerLine(BaseInputTransport):
    """The caller's end of the line: speech when there is some, silence otherwise."""

    def __init__(self, voice: PiperVoice, clock) -> None:
        super().__init__(TransportParams(audio_in_enabled=True, audio_in_sample_rate=RATE))
        self._voice, self._clock = voice, clock
        self._speech = np.zeros(0, dtype=np.int16)
        self._pump_task: asyncio.Task | None = None
        self.track: list[tuple[float, np.ndarray]] = []

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._pump_task = self.create_task(self._pump(), "caller_audio")

    async def cleanup(self) -> None:
        if self._pump_task:
            await self.cancel_task(self._pump_task)
            self._pump_task = None
        await super().cleanup()

    @property
    def speaking(self) -> bool:
        return len(self._speech) > 0

    def _synthesize(self, text: str) -> np.ndarray:
        chunks = list(self._voice.synthesize(text))
        audio = np.concatenate([c.audio_int16_array for c in chunks])
        return resample(audio, chunks[0].sample_rate, RATE)

    async def say(self, line: list) -> float:
        """Speak a line. Returns when it will end."""
        parts = [
            np.zeros(int(PAUSE_SECS * RATE), dtype=np.int16)
            if part is PAUSE
            else await asyncio.to_thread(self._synthesize, part)
            for part in line
        ]
        speech = np.concatenate(parts)
        self.track.append((self._clock(), speech))
        self._speech = speech
        return self._clock() + len(speech) / RATE

    async def _pump(self) -> None:
        size = int(RATE * FRAME_SECS)
        due = time.monotonic()
        while True:
            chunk, self._speech = self._speech[:size], self._speech[size:]
            chunk = np.pad(chunk, (0, size - len(chunk)))
            await self.push_audio_frame(
                InputAudioRawFrame(audio=chunk.tobytes(), sample_rate=RATE, num_channels=1)
            )
            due += FRAME_SECS
            await asyncio.sleep(max(0, due - time.monotonic()))


class RileyLine(BaseOutputTransport):
    """What the caller hears, played in real time and kept."""

    def __init__(self, clock) -> None:
        super().__init__(TransportParams(audio_out_enabled=True, audio_out_sample_rate=OUT_RATE))
        self._clock = clock
        self._until = 0.0
        self.track: list[tuple[float, np.ndarray]] = []

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_frame(self, frame: Frame) -> bool:
        if not isinstance(frame, OutputAudioRawFrame):
            return False
        audio = np.frombuffer(frame.audio, dtype=np.int16)
        at = max(self._clock(), self._until)
        self.track.append((at, audio))
        self._until = at + len(audio) / frame.sample_rate
        await asyncio.sleep(max(0, self._until - self._clock()))
        return True


class Ears(FrameProcessor):
    """The caller's ears: what Riley says, and when she starts and stops."""

    def __init__(self, clock) -> None:
        super().__init__()
        self._clock = clock
        self.lines: list[Line] = []
        self.heard = ""  # since the caller last spoke
        self._line: Line | None = None  # what Riley is saying
        self.speaking = False
        self.changed_at = 0.0
        self.ended = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        now = self._clock()
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, BotStartedSpeakingFrame):
                self.speaking, self.changed_at = True, now
                self._line = Line("riley", "", now)
                self.lines.append(self._line)
            elif isinstance(frame, BotStoppedSpeakingFrame):
                self.speaking, self.changed_at = False, now
                if self._line:
                    self._line.end = now
            elif isinstance(frame, TTSTextFrame) and self._line:
                self.heard = f"{self.heard} {frame.text}".strip()
                self._line.text = f"{self._line.text} {frame.text}".strip()
            elif isinstance(frame, EndFrame):
                self.ended.set()
        await self.push_frame(frame, direction)


class Transcripts(BaseObserver):
    """What the speech-to-text made of the caller's words."""

    def __init__(self) -> None:
        super().__init__()
        self.finals: list[str] = []
        self._seen: set[int] = set()

    async def on_push_frame(self, data: FramePushed) -> None:
        if isinstance(data.frame, TranscriptionFrame) and data.frame.id not in self._seen:
            self._seen.add(data.frame.id)
            self.finals.append(data.frame.text)


def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    if rate == to:
        return audio
    n = int(len(audio) * to / rate)
    points = np.linspace(0, len(audio) - 1, n)
    return np.interp(points, np.arange(len(audio)), audio).astype(np.int16)


def mix(track: list[tuple[float, np.ndarray]], rate: int, secs: float) -> np.ndarray:
    out = np.zeros(int(secs * OUT_RATE), dtype=np.int16)
    for at, audio in track:
        audio = resample(audio, rate, OUT_RATE)
        i = int(at * OUT_RATE)
        audio = audio[: max(0, len(out) - i)]
        out[i : i + len(audio)] = audio
    return out


async def run(out: Path, voice_name: str, max_secs: float, pace: float) -> int:
    settings = load_settings()
    business = load_business(settings.business_file)
    if pace:
        # Riley would ask "Are you still there?" while the caller waits.
        silence = replace(business.calls.silence, ask_after_secs=pace + 30)
        business = replace(business, calls=replace(business.calls, silence=silence))
    PIPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not (PIPER_CACHE_DIR / f"{voice_name}.onnx").exists():
        download_voice(voice_name, PIPER_CACHE_DIR)
    voice = PiperVoice.load(PIPER_CACHE_DIR / f"{voice_name}.onnx")

    started = time.monotonic()

    def clock() -> float:
        return time.monotonic() - started

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = SQLiteCalendarStore(Path(folder) / "bookings.db", business.booking)
        calendar = AsyncCalendar(store)
        caller, line = Caller(), CallerLine(voice, clock)
        riley, ears, transcripts = RileyLine(clock), Ears(clock), Transcripts()
        call = build_call(
            business,
            calendar,
            uuid.uuid4().hex,
            stt=build_stt(settings),
            llm=build_llm(settings, build_system_prompt(business, calendar.now())),
            tts=build_tts(settings),
            transport_input=line,
            transport_output=riley,
            vad_analyzer=SileroVADAnalyzer(),
            observers=[TTFBLogger(), transcripts],
            after_output=[ears],
            enable_rtvi=False,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(call.worker)
        running = asyncio.create_task(runner.run())
        await call.start()

        cuts: list[tuple[float, float]] = []
        spoke_at = 0.0  # when the caller last finished a line

        async def speak(words: list) -> None:
            nonlocal spoke_at
            text = " ".join(p for p in words if p is not PAUSE)
            entry = Line("caller", text, clock())
            ears.lines.append(entry)
            ears.heard = ""
            entry.end = spoke_at = await line.say(words)
            entry.start = line.track[-1][0]

        while clock() < max_secs and not ears.ended.is_set() and not running.done():
            await asyncio.sleep(0.05)
            if line.speaking or not ears.heard:
                continue
            for_secs = clock() - ears.changed_at
            if ears.speaking and for_secs > 1.5:
                if words := caller.interruption(ears.heard):
                    await speak(words)
            elif (
                for_secs > THINK_SECS
                and clock() > spoke_at + pace
                and not ears.speaking
                and not caller.done
                and (words := caller.answer(ears.heard))
            ):
                if pace:
                    cuts.append((ears.changed_at + THINK_SECS, clock()))
                await speak(words)
        # Let Riley finish, then hang up.
        try:
            await asyncio.wait_for(ears.ended.wait(), timeout=6)
        except TimeoutError:
            await call.worker.queue_frame(EndFrame())
        try:
            await asyncio.wait_for(running, timeout=8)
        except TimeoutError:
            await runner.cancel()
        bookings = store.find("5550142233")

    secs = clock()
    stereo = np.stack([mix(line.track, RATE, secs), mix(riley.track, OUT_RATE, secs)], axis=1)
    keep = np.ones(len(stereo), dtype=bool)
    for start, end in cuts:
        keep[int(start * OUT_RATE) : int(end * OUT_RATE)] = False
    stereo = stereo[keep]
    for entry in ears.lines:
        # Where the line is in the recording.
        gone = [min(end, entry.start) - start for start, end in cuts if start < entry.start]
        entry.start, entry.end = entry.start - sum(gone), entry.end - sum(gone)
    with wave.open(str(out.with_suffix(".wav")), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(OUT_RATE)
        f.writeframes(stereo.tobytes())

    lines = [entry for entry in ears.lines if entry.text]
    print()
    waits = []
    for i, entry in enumerate(lines):
        wait = ""
        if i and entry.who == "riley" and lines[i - 1].who == "caller":
            waits.append(entry.start - lines[i - 1].end)
            wait = f"  [answered in {waits[-1]:.1f} s]"
        print(f"{entry.start:6.1f}  {entry.who:>6}: {entry.text}{wait}")
    booked = [
        f"{b.details.name}, {b.details.phone}, {b.details.address}, {b.slot.start:%a %d %b %H:%M}"
        for b in bookings
    ]
    print(f"\nHeard by speech-to-text: {transcripts.finals}")
    print(f"Slowest answer: {max(waits, default=0):.1f} s")
    print(f"Booked: {booked or 'nothing'}")
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "lines": [asdict(entry) for entry in lines],
                "transcripts": transcripts.finals,
                "booked": booked,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return 0 if booked else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("simulated-call"))
    parser.add_argument("--voice", default="en_US-kristin-medium", help="the caller's Piper voice")
    parser.add_argument("--max-secs", type=float, default=180)
    parser.add_argument(
        "--pace",
        type=float,
        default=0,
        help="seconds between the caller's lines, for free-tier limits; cut from the recording",
    )
    parser.add_argument("--verbose", action="store_true", help="show Pipecat debug logs")
    args = parser.parse_args()
    use_utf8_output()
    load_dotenv(override=True)
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.verbose else os.getenv("LOG_LEVEL", "WARNING"))
    return asyncio.run(run(args.out, args.voice, args.max_secs, args.pace))


if __name__ == "__main__":
    sys.exit(main())
