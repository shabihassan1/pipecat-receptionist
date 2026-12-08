"""Turning calendar data into words a caller can follow, and caller words into data.

The LLM is given these phrasings ready-made instead of being asked to turn
"2026-12-09T08:00" into speech itself. Code gets the date arithmetic right
every time; a model sometimes says the wrong weekday.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from receptionist.calendar import Slot

_NATO = {
    "A": "alpha", "C": "charlie", "D": "delta", "E": "echo", "F": "foxtrot", "H": "hotel",
    "J": "juliett", "K": "kilo", "M": "mike", "N": "november", "P": "papa", "R": "romeo",
    "T": "tango", "U": "uniform", "V": "victor", "W": "whiskey", "X": "x-ray", "Y": "yankee",
}  # fmt: skip

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip


def _ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _hour(moment: datetime) -> str:
    """8:00 is "8", 12:00 is "noon", 14:00 is "2", 14:30 is "2:30"."""
    if moment.hour == 12 and moment.minute == 0:
        return "noon"
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment.minute:02d}" if moment.minute else str(hour)


def say_day(day: date, today: date) -> str:
    """ "today", "tomorrow", or "Friday the 11th"."""
    if day == today:
        return "today"
    if day == today + timedelta(days=1):
        return f"tomorrow, {day:%A} the {_ordinal(day.day)}"
    return f"{day:%A} the {_ordinal(day.day)}"


def say_window(slot: Slot, today: date) -> str:
    """A window as a receptionist says it: "Wednesday the 9th, between 8 and 10 in the morning"."""
    start, end = slot.start, slot.end
    # A window that touches noon says "noon", which is clear on its own.
    if end.hour < 12:
        part = " in the morning"
    elif start.hour > 12 or (start.hour == 12 and start.minute):
        part = " in the afternoon"
    else:
        part = ""
    return f"{say_day(start.date(), today)}, between {_hour(start)} and {_hour(end)}{part}"


def spoken_digits(text: str) -> str:
    """Every digit in a piece of speech, in order: "five five 5, oh one" is "55501"."""
    words = re.findall(r"[a-z]+|\d", text.lower())
    return "".join(_DIGIT_WORDS.get(w, w) for w in words if w.isdigit() or w in _DIGIT_WORDS)


def normalize_phone(text: str) -> str | None:
    """A US phone number's ten digits, or None if it doesn't have ten.

    Accepts the forms an LLM or transcript produces: "(555) 014-2233",
    "555 014 2233", "+1 555 014 2233", "five five five ...". A leading
    country code 1 is dropped.
    """
    digits = spoken_digits(text)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits if len(digits) == 10 else None


def say_phone(digits: str) -> str:
    """Digit by digit, grouped the way people say numbers: "5 5 5, 0 1 4, 2 2 3 3"."""
    groups = (digits[:3], digits[3:6], digits[6:]) if len(digits) == 10 else (digits,)
    return ", ".join(" ".join(group) for group in groups)


def spell_code(code: str) -> str:
    """ "K7PA" as "K as in kilo, 7, P as in papa, A as in alpha"."""
    return ", ".join(f"{ch} as in {_NATO[ch]}" if ch in _NATO else ch for ch in code)
