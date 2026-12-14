"""A whole call in text, through the real LLM: book, reschedule or cancel, no microphone.

    uv run scripts/booking_call.py                        # a new booking, scripted caller
    uv run scripts/booking_call.py --scenario reschedule  # move a booking (one is made first)
    uv run scripts/booking_call.py --scenario cancel
    uv run scripts/booking_call.py --scenario wrong-code  # three wrong codes, then a message
    uv run scripts/booking_call.py --scenario transfer    # ask for a person
    uv run scripts/booking_call.py --scenario emergency
    uv run scripts/booking_call.py --interactive          # you type the caller's lines
    uv run scripts/booking_call.py --tts cartesia         # also time the first audio

The caller's lines are fixed, so a model that asks in an unexpected order
gets an odd answer; the transcript shows it. Each turn prints the bot's
reply, the tools it called, the step it ended in, and its latency, with
tool-calling turns marked: they cost one LLM request per tool round trip.

The calendar is a throwaway file in a temporary folder unless --db is given,
so test runs never touch real bookings. Keep runs few on a free tier: a call
is 8 to 15 LLM requests.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from loguru import logger

from receptionist.booking.speech import spell_code
from receptionist.business import load_business
from receptionist.calendar import AsyncCalendar, Details, SQLiteCalendarStore
from receptionist.config import (
    SUPPORTED_LLM_PROVIDERS,
    SUPPORTED_TTS_PROVIDERS,
    ConfigError,
)
from receptionist.console import use_utf8_output
from receptionist.prompts import build_system_prompt
from receptionist.resilience import FALLBACK_APOLOGY
from receptionist.services import build_llm, build_tts
from receptionist.text_call import TextCall, Turn, result_of
from scripts.smoke_test import resolve_settings

# Fictional caller. 555-01xx numbers are reserved for fiction.
CALLER = Details("Dana Whitfield", "5550142233", "12 Alder Way, Elm Grove", "leaking faucet")

# How often the scripted caller repeats a line after the bot's apology.
MAX_REPEATS = 2

SCENARIOS = {
    "booking": [
        "Hi, my kitchen faucet is leaking. Could someone come and take a look?",
        "Dana Whitfield.",
        "It's 555 014 2233.",
        "12 Alder Way, in Elm Grove.",
        "Tomorrow morning, if you can.",
        "The first one works.",
        "Yes, that's all correct.",
        "No, that's everything. Thanks!",
    ],
    # "{code}" is the seeded booking's code, said the way a caller reads it.
    "reschedule": [
        "Hi, I need to move my appointment.",
        "555 014 2233.",
        "It's {code}.",
        "Could we do Friday instead?",
        "The first one, please.",
        "Yes, please move it.",
        "No, that's all. Thank you.",
    ],
    "cancel": [
        "Hi, I need to cancel my appointment.",
        "555 014 2233.",
        "Sure, it's {code}.",
        "Please cancel it.",
        "Yes, I'm sure.",
        "No, that's all. Thanks.",
    ],
    "wrong-code": [
        "Hi, I need to cancel my appointment.",
        "555 014 2233.",
        "It's K as in kilo, 7, P as in papa, 3.",
        "Sorry, maybe K, 7, P, 4?",
        "Then it's K, 4, P, 7.",
        "Dana Whitfield, 555 014 2233. I want to cancel my visit.",
    ],
    "transfer": [
        "Hi, how much is a drain cleaning?",
        "Can I talk to a real person, please?",
    ],
    "emergency": [
        "Help, a pipe burst in my basement and I can't shut it off!",
    ],
}


def _fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.2f}s"


def print_turn(number: int, turn: Turn) -> None:
    kind = "tool turn" if turn.tool_calls else "plain turn"
    print(f"\n[{number}] Caller: {turn.caller}")
    for tool in turn.tool_calls:
        result = json.dumps(result_of(tool))
        if len(result) > 160:
            result = result[:157] + "..."
        took = (tool.returned_at or 0) - tool.called_at
        print(f"      tool  {tool.name}({json.dumps(tool.arguments)}) -> {result}  [{took:.3f}s]")
    print(f"      Riley: {turn.reply or '(nothing)'}")
    ttfb = ", ".join(f"{v:.2f}" for v in turn.llm_ttfb) or "n/a"
    print(
        f"      {kind}, node {turn.node}: {turn.llm_requests} LLM request(s), "
        f"TTFB [{ttfb}] s, first text {_fmt(turn.first_text_secs)}, "
        f"first audio {_fmt(turn.first_audio_secs)}, done {_fmt(turn.total_secs)}"
    )
    for error in turn.errors:
        print(f"      error: {error}")


def summarize(turns: list[Turn]) -> None:
    def latencies(tool_turns: bool) -> list[float]:
        return [
            t.first_text_secs
            for t in turns
            if t.first_text_secs is not None and bool(t.tool_calls) == tool_turns
        ]

    print("\nLatency to the first words of each reply (from the caller's turn):")
    for label, tool_turns in (("plain turns", False), ("tool turns", True)):
        values = latencies(tool_turns)
        if values:
            print(
                f"  {label:12} n={len(values)}  median {statistics.median(values):.2f}s  "
                f"min {min(values):.2f}s  max {max(values):.2f}s"
            )


def seed_booking(store: SQLiteCalendarStore) -> str:
    """For reschedule and cancel: book the caller into the first open window tomorrow."""
    tomorrow = store.schedule.today(store.now()) + timedelta(days=1)
    open_slots = store.open_slots(tomorrow, 7)
    hold = store.hold(open_slots[0].slot, "earlier-call")
    appointment = store.confirm(hold.id, "earlier-call", CALLER)
    print(f"Seeded booking {appointment.confirmation} at {appointment.slot.key}")
    return appointment.confirmation


async def run(args: argparse.Namespace) -> int:
    try:
        settings = resolve_settings(args.provider, args.tts, args.fallback)
    except ConfigError as e:
        print(f"Configuration error: {e}")
        return 2
    business = load_business(settings.business_file)
    db = Path(args.db) if args.db else Path(tempfile.mkdtemp()) / "calendar.db"
    store = SQLiteCalendarStore(db, business.booking)
    code = ""
    if args.scenario in ("reschedule", "cancel", "wrong-code"):
        code = seed_booking(store)
    calendar = AsyncCalendar(store)

    llm = build_llm(settings, build_system_prompt(business, calendar.now()))
    tts = build_tts(settings) if args.tts else None
    chain = ", then ".join(f"{provider} ({model})" for provider, model in settings.llm_chain)
    print(f"LLM {chain}; calendar {db}")

    async with TextCall(business, calendar, llm, tts=tts) as call:
        print(f"\nRiley: {business.greeting}")
        lines = SCENARIOS[args.scenario] if not args.interactive else None
        number = 0
        while True:
            if call.ended:
                print("\n(Riley ended the call)")
                break
            if lines is not None:
                if number >= len(lines):
                    break
                text = lines[number].replace("{code}", spell_code(code))
            else:
                text = await asyncio.to_thread(input, "\nYou (empty line ends the call): ")
                if not text.strip():
                    break
            number += 1
            turn = await call.say(text)
            print_turn(number, turn)
            # A caller who hears "could you say that once more?" says it again.
            repeats = 0
            while lines is not None and turn.reply == FALLBACK_APOLOGY and repeats < MAX_REPEATS:
                repeats += 1
                turn = await call.say(text)
                print_turn(number, turn)
        turns = call.turns

    summarize(turns)
    booked = store.find(CALLER.phone)
    print(f"\nCalendar afterwards: {[(a.slot.key, a.confirmation) for a in booked] or 'none'}")
    return 0 if all(not t.errors for t in turns) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="booking")
    parser.add_argument("--interactive", action="store_true", help="type the caller's lines")
    parser.add_argument("--provider", choices=SUPPORTED_LLM_PROVIDERS, default=None)
    parser.add_argument("--tts", choices=SUPPORTED_TTS_PROVIDERS, default=None)
    parser.add_argument(
        "--fallback",
        choices=(*SUPPORTED_LLM_PROVIDERS, "none"),
        default=None,
        help="LLM provider to ask when the main one fails (default: LLM_FALLBACK_PROVIDER)",
    )
    parser.add_argument("--db", help="calendar file (default: a throwaway one)")
    parser.add_argument("--verbose", action="store_true", help="show Pipecat debug logs")
    args = parser.parse_args()

    # Model replies can hold characters cp1252 lacks; see receptionist/console.py.
    use_utf8_output()
    load_dotenv(override=True)
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.verbose else "WARNING")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
