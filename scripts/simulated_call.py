"""A whole voice call with no microphone: a simulated caller phones the real bot.

The caller is a local Piper voice, or a Cartesia one. It listens for what Riley asks, answers it,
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
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import uuid
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from loguru import logger
from pipecat.audio.utils import create_file_resampler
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
Voice = Callable[[str], tuple[np.ndarray, int]]  # text to audio and its sample rate
PAUSE = object()  # a pause inside a line, as people make in phone numbers
PAUSE_SECS = 0.6

NAMES = {"masculine": "Daniel Miller", "feminine": "Emily Miller"}
PHONE = ["Sure, it's five five five,", PAUSE, "zero one four,", PAUSE, "two two three three."]
ADDRESS = ["It's twelve Alder Way, in Brookfield."]


@dataclass
class Line:
    who: str
    text: str
    start: float
    end: float = 0.0


class Caller:
    """What the caller says next, given what Riley just said."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.last: list = []
        self.interrupted = False
        self.done = False

    def interruption(self, heard: str) -> list | None:
        """Something to say over Riley: once, while she offers times."""
        if not self.interrupted and "between" in heard.lower() and "read" not in heard.lower():
            self.interrupted = True
            return ["Oh, sorry, before I forget. What's your number, in case I need to call back?"]
        return None

    def answer(self, heard: str) -> list | None:
        """The reply to what Riley said, or None when the call is over."""
        text = heard.lower().replace("\u2019", "'")

        def said(*phrases: str) -> bool:
            # Whole words: "your phone" is not "our phone".
            return any(re.search(rf"\b{re.escape(p)}", text) for p in phrases)

        if said("please hold", "goodbye", "bye"):
            self.done = True
            return None
        if said("trouble on my end", "say that once more", "didn't catch", "still there"):
            return self.last or ["Yes, I'm here."]
        if said("how can i help"):
            line = [
                "Hi Riley. My kitchen sink's been leaking since last night. "
                "Any chance someone could come out tomorrow morning?"
            ]
        elif said("read that back", "is that all", "all correct", "is that right"):
            line = ["Yes, that's all correct."]
        elif said("confirmation code", "you're booked", "you're all set", "is booked"):
            line = ["Perfect. No, that's everything. Thanks so much, Riley!"]
        elif self.interrupted and said("0 1 0", "our number", "number is", "call us"):
            line = ["Got it, thanks. And that first time works great for me."]
        elif said("anything else"):
            line = ["No, that's everything. Thanks so much, Riley!"]
        elif said("name", "speaking with", "who am i"):
            line = [f"It's {self.name}."]
        elif said("address", "where should we", "send the technician"):
            line = ADDRESS
        elif said("phone number", "your number", "number to reach", "best number", "digit"):
            line = PHONE
        elif said("between", "which", "work for you", "works better", "prefer", "window"):
            line = ["The first one works great for me."]
        else:
            line = ["Sorry, could you say that again?"]
        self.last = line
        return line


def piper_voice(name: str) -> Voice:
    """A local voice: free, but it sounds like a computer."""
    PIPER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not (PIPER_CACHE_DIR / f"{name}.onnx").exists():
        download_voice(name, PIPER_CACHE_DIR)
    voice = PiperVoice.load(PIPER_CACHE_DIR / f"{name}.onnx")

    def say(text: str) -> tuple[np.ndarray, int]:
        chunks = list(voice.synthesize(text))
        return np.concatenate([c.audio_int16_array for c in chunks]), chunks[0].sample_rate

    return say


def cartesia_voice(voice_id: str, api_key: str) -> Voice:
    """A natural voice from Cartesia, for a recording worth sharing.

    The caller says the same lines on every call, so each is kept on disk and
    costs credits once.
    """
    folder = Path(tempfile.gettempdir()) / "simulated-caller" / voice_id
    folder.mkdir(parents=True, exist_ok=True)

    def say(text: str) -> tuple[np.ndarray, int]:
        kept = folder / f"{hashlib.sha256(text.encode()).hexdigest()[:16]}.pcm"
        if kept.exists():
            return np.frombuffer(kept.read_bytes(), dtype=np.int16), OUT_RATE
        reply = httpx.post(
            "https://api.cartesia.ai/tts/bytes",
            headers={"Authorization": f"Bearer {api_key}", "Cartesia-Version": "2025-04-16"},
            json={
                "model_id": "sonic-3.6",
                "transcript": text,
                "voice": {"mode": "id", "id": voice_id},
                "language": "en",
                "output_format": {
                    "container": "raw",
                    "encoding": "pcm_s16le",
                    "sample_rate": OUT_RATE,
                },
            },
            timeout=30,
        )
        if reply.is_error:
            raise RuntimeError(f"The caller's voice failed: {reply.status_code} {reply.text}")
        kept.write_bytes(reply.content)
        return np.frombuffer(reply.content, dtype=np.int16), OUT_RATE

    return say


def cartesia_gender(voice_id: str, api_key: str) -> str:
    reply = httpx.get(
        f"https://api.cartesia.ai/voices/{voice_id}",
        headers={"Authorization": f"Bearer {api_key}", "Cartesia-Version": "2025-04-16"},
        timeout=30,
    )
    reply.raise_for_status()
    return reply.json().get("gender") or ""


class CallerLine(BaseInputTransport):
    """The caller's end of the line: speech when there is some, silence otherwise."""

    def __init__(self, voice: Voice, clock) -> None:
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

    async def say(self, line: list) -> float:
        """Speak a line. Returns when it will end."""
        parts = []
        for part in line:
            if part is PAUSE:
                parts.append(np.zeros(int(PAUSE_SECS * OUT_RATE), dtype=np.int16))
            else:
                audio, rate = await asyncio.to_thread(self._voice, part)
                parts.append(await resample(audio, rate, OUT_RATE))
        speech = np.concatenate(parts)
        self.track.append((self._clock(), speech))
        self._speech = await resample(speech, OUT_RATE, RATE)
        return self._clock() + len(speech) / OUT_RATE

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
        # Audio arrives in 40 ms pieces, each a few milliseconds late. Placed at
        # its arrival time, every piece would leave a gap before it, which is
        # heard as hiss, so speech that goes on is joined end to end.
        now = self._clock()
        at = self._until if now - self._until < 0.15 else now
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


async def resample(audio: np.ndarray, rate: int, to: int) -> np.ndarray:
    if rate == to:
        return audio
    data = await create_file_resampler().resample(audio.tobytes(), rate, to)
    return np.frombuffer(data, dtype=np.int16)


def mix(track: list[tuple[float, np.ndarray]], secs: float) -> np.ndarray:
    """A track's pieces, each at its place, as one recording at OUT_RATE."""
    out = np.zeros(int(secs * OUT_RATE), dtype=np.int16)
    for at, audio in track:
        i = round(at * OUT_RATE)
        audio = audio[: max(0, len(out) - i)]
        out[i : i + len(audio)] = audio
    return out


async def run(
    out: Path, voice_name: str, caller_name: str | None, max_secs: float, pace: float
) -> int:
    settings = load_settings()
    business = load_business(settings.business_file)
    if pace:
        # Riley would ask "Are you still there?" while the caller waits.
        silence = replace(business.calls.silence, ask_after_secs=pace + 30)
        business = replace(business, calls=replace(business.calls, silence=silence))
    provider, _, voice_id = voice_name.partition(":")
    if provider == "cartesia":
        if not (settings.cartesia_api_key and voice_id):
            sys.exit("--voice cartesia:<voice id> needs a voice id and CARTESIA_API_KEY.")
        voice = cartesia_voice(voice_id, settings.cartesia_api_key)
        gender = cartesia_gender(voice_id, settings.cartesia_api_key)
    else:
        voice, gender = piper_voice(voice_name), "feminine"
    # A man's voice shouldn't say it is Emily.
    caller_name = caller_name or NAMES.get(gender, NAMES["feminine"])

    started = time.monotonic()

    def clock() -> float:
        return time.monotonic() - started

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        store = SQLiteCalendarStore(Path(folder) / "bookings.db", business.booking)
        calendar = AsyncCalendar(store)
        caller, line = Caller(caller_name), CallerLine(voice, clock)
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

        try:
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
        except RuntimeError as e:
            # Out of credits, say. Hang up instead of waiting on a dead call.
            await runner.cancel()
            sys.exit(str(e))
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
    stereo = np.stack([mix(line.track, secs), mix(riley.track, secs)], axis=1)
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
    parser.add_argument(
        "--voice",
        default="en_US-kristin-medium",
        help="the caller: a Piper voice, or cartesia:<voice id>",
    )
    parser.add_argument("--name", help="the caller's name; by default one that suits the voice")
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
    return asyncio.run(run(args.out, args.voice, args.name, args.max_secs, args.pace))


if __name__ == "__main__":
    sys.exit(main())
