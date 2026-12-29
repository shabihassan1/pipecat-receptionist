"""Turning calendar data into words a caller can follow, and caller words into data.

The LLM is given these phrasings ready-made instead of being asked to turn
"2026-12-09T08:00" into speech itself. Code gets the date arithmetic right
every time; a model sometimes says the wrong weekday.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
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


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DAY_SAID = re.compile(
    r"\b(?P<ruled_out>(?:not|can't|cannot|except|isn't|won't)\s+(?:\w+\s+){0,2})?"
    rf"(?P<day>day after tomorrow|today|tomorrow|{'|'.join(_WEEKDAYS)})\b"
)


def day_said(text: str, today: date) -> date | None:
    """The last day a caller named, or None: "tomorrow", "Friday", "the day after tomorrow".

    None too if that day was ruled out ("not tomorrow"). A weekday is the next
    one after today.
    """
    found = list(_DAY_SAID.finditer(text.lower().replace("\u2019", "'")))
    if not found or found[-1]["ruled_out"]:
        return None
    word = found[-1]["day"]
    if word in _WEEKDAYS:
        return today + timedelta(days=(_WEEKDAYS.index(word) - today.weekday() - 1) % 7 + 1)
    return today + timedelta(days=("today", "tomorrow", "day after tomorrow").index(word))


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


# A phone number written the usual ways in the LLM's text: "(555) 010-4477",
# "555-010-4477", "555.010.4477", "555 010 4477", "+1 555 010 4477", or a local
# "555-0142". Not part of a longer number, a decimal, an amount or a hyphenated
# run of digits, so dates ("2026-12-16"), prices and times are left alone. US
# area codes and exchanges don't start with 0 or 1, which keeps a range like
# "100-2000" out; one like "250-1000" would still be read as a number.
# Models also write the hyphen as a non-breaking or longer one: GPT-OSS does
# every time ("(555) 010\u20114477").
_DASH = r"\-\u2010-\u2015\u2212"
_PHONE_IN_TEXT = re.compile(
    rf"(?<![\w.$€£{_DASH}])"
    r"(?:"
    rf"(?:\+?1[\s.{_DASH}]?)?(?:\([2-9]\d{{2}}\)\s?|[2-9]\d{{2}}[\s.{_DASH}])\d{{3}}[\s.{_DASH}]\d{{4}}"
    rf"|[2-9]\d{{2}}[{_DASH}]\d{{4}}"
    r")"
    rf"(?![\w$€£]|[.{_DASH}]\d)"
)


def _say_phone_in_text(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if len(digits) == 7:
        return f"{' '.join(digits[:3])}, {' '.join(digits[3:])}"
    if len(digits) == 11:  # a country code 1, kept so no digit is dropped
        return f"1, {say_phone(digits[1:])}"
    return say_phone(digits)


async def speak_phone_numbers(text: str, text_type: object = None) -> str:
    """A TTS text transform: phone numbers read digit by digit, with a pause per group.

    Voices read "(555) 010-4477" as "five hundred fifty-five, zero ten, dash,
    four thousand ..." (Piper does). This rewrites it as "5 5 5, 0 1 0, 4 4 7 7",
    the same way the bot's own read-backs are written (``say_phone``). It runs
    on the TTS service only, so the conversation keeps the number as written.
    Digits stay in order and only separators change, which keeps word timing intact.
    """
    return _PHONE_IN_TEXT.sub(_say_phone_in_text, text)


# Ten digits said or written any way: "five-five-five, zero-one-four, ...", "5 5 5, 0 1 4".
_TEN_DIGITS = re.compile(
    rf"\b(?:(?:{'|'.join(_DIGIT_WORDS)}|\d)[\s,.{_DASH}()]*){{9}}(?:{'|'.join(_DIGIT_WORDS)}|\d)\b",
    re.IGNORECASE,
)


def own_numbers_right(
    *numbers: str, said_by_caller: Callable[[str], bool] = lambda digits: False
) -> Callable[[str, object], Awaitable[str]]:
    """A TTS text transform: a business number the model got slightly wrong, put right.

    Seen in a simulated call: asked for the business's number, the model said
    "five five five, zero one four, four four seven seven". It had mixed in the
    caller's own number, and a caller would have rung a stranger. A number that
    is at most two digits off one of ``numbers`` is said as that one, unless it
    is one the caller gave (``said_by_caller``, asked with its ten digits).
    """
    ours = [digits for number in numbers if (digits := normalize_phone(number))]

    def fix(match: re.Match[str]) -> str:
        said = spoken_digits(match.group(0))
        if len(said) != 10 or said_by_caller(said):
            return match.group(0)
        off = {own: sum(a != b for a, b in zip(said, own, strict=True)) for own in ours}
        nearest = min(off, key=lambda own: off[own], default=None)
        return say_phone(nearest) if nearest and off[nearest] <= 2 else match.group(0)

    async def transform(text: str, text_type: object = None) -> str:
        return _TEN_DIGITS.sub(fix, text)

    return transform


def spell_code(code: str) -> str:
    """ "K7PA" as "K as in kilo, 7, P as in papa, A as in alpha"."""
    return ", ".join(f"{ch} as in {_NATO[ch]}" if ch in _NATO else ch for ch in code)


# --- Confirmation codes, as callers say them -----------------------------------

# Every NATO word, not only the ones codes use: a caller who says "oscar" means
# O, which no code contains, so the code is simply wrong rather than misread.
_NATO_WORDS = {
    "alpha": "A", "alfa": "A", "bravo": "B", "charlie": "C", "delta": "D", "echo": "E",
    "foxtrot": "F", "golf": "G", "hotel": "H", "india": "I", "juliet": "J", "juliett": "J",
    "kilo": "K", "lima": "L", "mike": "M", "november": "N", "oscar": "O", "papa": "P",
    "quebec": "Q", "romeo": "R", "sierra": "S", "tango": "T", "uniform": "U", "victor": "V",
    "whiskey": "W", "whisky": "W", "xray": "X", "x-ray": "X", "yankee": "Y", "zulu": "Z",
}  # fmt: skip

# How speech-to-text writes a letter said on its own: "kay", "double you".
_LETTER_NAMES = {
    "ay": "A", "bee": "B", "see": "C", "sea": "C", "dee": "D", "ee": "E", "ef": "F", "eff": "F",
    "gee": "G", "aitch": "H", "jay": "J", "kay": "K", "el": "L", "em": "M", "en": "N",
    "pea": "P", "pee": "P", "cue": "Q", "queue": "Q", "are": "R", "ar": "R", "ess": "S",
    "tea": "T", "tee": "T", "you": "U", "vee": "V", "ex": "X", "why": "Y", "zed": "Z", "zee": "Z",
}  # fmt: skip

# Words around a code that are not part of it: "my code is K7P3".
_CODE_FILLER = {
    "my", "code", "is", "its", "it's", "it", "the", "confirmation", "number", "uh", "um",
    "and", "then", "that's", "thats", "ok", "okay", "so", "yes", "yeah", "sure",
}  # fmt: skip


def normalize_spoken_code(text: str) -> str:
    """A confirmation code as a caller or an LLM might pass it, in its stored form.

    Handles "K7P3", "k-7 p 3", "K as in kilo, 7, P as in papa, 3", "kilo seven
    papa three" and "kay seven pee three". In "K as in kilo" (or "K for kilo")
    the example word decides the letter: speech-to-text gets "kilo" right more
    often than a lone "K", which it may write as "OK" or "Kay". Words that are
    neither letters nor digits are dropped.
    """
    words = re.findall(r"x-ray|[a-z]+'[a-z]+|[a-z0-9]+", text.lower())
    code = []
    i = 0
    while i < len(words):
        word = words[i]
        # "K as in kilo" / "K for kilo": take the letter from the example word.
        if words[i + 1 : i + 3] == ["as", "in"] and i + 3 < len(words):
            code.append(_NATO_WORDS.get(words[i + 3], words[i + 3][0].upper()))
            i += 4
            continue
        if words[i + 1 : i + 2] == ["for"] and i + 2 < len(words) and len(word) <= 3:
            code.append(_NATO_WORDS.get(words[i + 2], words[i + 2][0].upper()))
            i += 3
            continue
        if word in _NATO_WORDS:
            code.append(_NATO_WORDS[word])
        elif word in _DIGIT_WORDS and word not in ("o", "oh"):
            code.append(_DIGIT_WORDS[word])
        elif word in _LETTER_NAMES:
            code.append(_LETTER_NAMES[word])
        elif word not in _CODE_FILLER:
            # "k7p3", "k", "7": each letter and digit as it is.
            code.append(word.upper())
        i += 1
    return "".join(code)


# --- Spelling names back ---------------------------------------------------------

# Common US surnames that have one usual spelling, so a caller gains nothing
# from hearing them spelled. A surname not in this list is spelled back in the
# read-back, letter by letter. Names with several common spellings (Gray/Grey,
# Reed/Reid, Gonzalez/Gonzales) are deliberately left out.
_COMMON_SURNAMES = """
    smith johnson williams brown jones miller davis wilson anderson thomas taylor
    moore jackson martin lee thompson white harris clark lewis robinson walker
    young allen king wright scott hill green adams nelson baker hall campbell
    mitchell carter roberts phillips evans turner parker edwards collins stewart
    morris murphy cook rogers morgan cooper peterson bailey kelly howard cox ward
    richardson watson brooks wood james bennett hughes price sanders long ross
    foster powell jenkins perry russell sullivan bell coleman butler henderson
    barnes fisher jordan hamilton graham griffin wallace west cole bryant gibson
    ellis stevens murray ford marshall owens harrison woods washington kennedy
    wells henry freeman webb tucker burns hunter gordon shaw mason black rose
    stone fox warren mills rice grant hunt hart knight lane ray berry carpenter
    lawrence garcia martinez lopez perez nguyen patel kim chen
"""
COMMON_SURNAMES = frozenset(_COMMON_SURNAMES.split())


def surname(name: str) -> str:
    """The last word of a full name: "Dana Whitfield" is "Whitfield"."""
    words = name.split()
    return words[-1].strip(".,") if words else ""


def needs_spelling(last_name: str) -> bool:
    """Whether to spell a surname back: unless every part is a common surname.

    "Smith" isn't spelled; "Whitfield" and "Smith-Whitfield" are.
    """
    parts = [p for p in re.split(r"[-'\s]", last_name.lower()) if p]
    return bool(parts) and not all(p in COMMON_SURNAMES for p in parts)


def spell_word(word: str) -> str:
    """Letter by letter, the way a receptionist spells: "W, H, I, T, F, I, E, L, D"."""
    names = {"-": "dash", "'": "apostrophe"}
    return ", ".join(names.get(ch, ch.upper()) for ch in word if ch.isalpha() or ch in names)
