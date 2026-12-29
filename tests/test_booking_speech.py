"""Calendar data in words a caller can follow, and caller words back into data."""

from datetime import date

import pytest
from support import local

from receptionist.booking.speech import (
    day_said,
    needs_spelling,
    normalize_phone,
    normalize_spoken_code,
    own_numbers_right,
    say_day,
    say_phone,
    say_window,
    speak_phone_numbers,
    spell_code,
    spell_word,
    spoken_digits,
    surname,
)
from receptionist.calendar import Slot

TODAY = date(2026, 12, 8)  # a Tuesday


@pytest.mark.parametrize(
    ("start", "end", "spoken"),
    [
        (8, 10, "between 8 and 10 in the morning"),
        (10, 12, "between 10 and noon"),
        (12, 14, "between noon and 2"),
        (14, 16, "between 2 and 4 in the afternoon"),
    ],
)
def test_windows_are_said_the_way_people_say_them(start, end, spoken):
    slot = Slot(local(9, start), local(9, end))

    assert say_window(slot, TODAY) == f"tomorrow, Wednesday the 9th, {spoken}"


@pytest.mark.parametrize(
    ("day", "spoken"),
    [
        (date(2026, 12, 8), "today"),
        (date(2026, 12, 9), "tomorrow, Wednesday the 9th"),
        (date(2026, 12, 11), "Friday the 11th"),
        (date(2026, 12, 21), "Monday the 21st"),
        (date(2026, 12, 22), "Tuesday the 22nd"),
        (date(2026, 12, 23), "Wednesday the 23rd"),
        (date(2027, 1, 13), "Wednesday the 13th"),
    ],
)
def test_days_are_said_relative_to_today(day, spoken):
    assert say_day(day, TODAY) == spoken


@pytest.mark.parametrize(
    ("text", "digits"),
    [
        ("5550142233", "5550142233"),
        ("(555) 014-2233", "5550142233"),
        ("1-555-014-2233", "5550142233"),
        ("my number is five five five oh one four two two three three", "5550142233"),
        ("555 0142", None),
        ("2 555 014 2233", None),
        ("", None),
    ],
)
def test_phone_numbers_need_ten_digits(text, digits):
    assert normalize_phone(text) == digits


def test_phone_numbers_are_read_back_in_groups():
    assert say_phone("5550142233") == "5 5 5, 0 1 4, 2 2 3 3"


def test_codes_are_spelled_phonetically():
    assert spell_code("K7PA") == "K as in kilo, 7, P as in papa, A as in alpha"


def test_digits_are_picked_out_of_speech_in_order():
    assert spoken_digits("It's five five 5, oh one... 4!") == "555014"
    assert spoken_digits("Dana Whitfield.") == ""


@pytest.mark.parametrize(
    ("spoken", "code"),
    [
        ("K7P3", "K7P3"),
        ("k7p3", "K7P3"),
        ("k-7 p 3", "K7P3"),
        ("K as in kilo, 7, P as in papa, 3", "K7P3"),
        ("kilo seven papa three", "K7P3"),
        ("Kay, seven, pee, three.", "K7P3"),
        ("My code is C as in Charlie, F for foxtrot, P as in Peter, 3.", "CFP3"),
        # The example word wins over a misheard letter: "OK as in kilo" is K.
        ("OK as in kilo 7 P as in papa 3", "K7P3"),
        ("x-ray 4 yankee 9", "X4Y9"),
        ("double check", "DOUBLECHECK"),
        ("", ""),
    ],
)
def test_spoken_codes_are_normalized(spoken, code):
    assert normalize_spoken_code(spoken) == code


def test_a_letter_no_code_uses_stays_so_the_code_fails_to_match():
    # "oscar" is O, which the code alphabet leaves out: a wrong code, not a guess.
    assert normalize_spoken_code("oscar one") == "O1"


@pytest.mark.parametrize(
    ("name", "spelled"),
    [
        ("Smith", False),
        ("smith", False),
        ("Whitfield", True),
        ("Smith-Jones", False),
        ("Smith-Whitfield", True),
        ("O'Brien", True),
        ("Nguyen", False),
    ],
)
def test_only_uncommon_surnames_are_spelled(name, spelled):
    assert needs_spelling(name) is spelled


def test_names_are_spelled_letter_by_letter():
    assert spell_word("Whitfield") == "W, H, I, T, F, I, E, L, D"
    assert spell_word("O'Brien") == "O, apostrophe, B, R, I, E, N"
    assert spell_word("Lee-Ann") == "L, E, E, dash, A, N, N"
    assert surname("Dana Whitfield") == "Whitfield"
    assert surname("Dana") == "Dana"


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Our number is (555) 010-4477.", "Our number is 5 5 5, 0 1 0, 4 4 7 7."),
        ("Call 555-010-4477 today", "Call 5 5 5, 0 1 0, 4 4 7 7 today"),
        ("555.010.4477", "5 5 5, 0 1 0, 4 4 7 7"),
        ("It's 555 010 4477, any time.", "It's 5 5 5, 0 1 0, 4 4 7 7, any time."),
        ("Dial +1 555 010 4477.", "Dial 1, 5 5 5, 0 1 0, 4 4 7 7."),
        ("Call 555-0142 now", "Call 5 5 5, 0 1 4 2 now"),
        # A non-breaking hyphen, as GPT-OSS writes it, and an en dash.
        ("Our number is (555) 010\u20114477.", "Our number is 5 5 5, 0 1 0, 4 4 7 7."),
        ("555\u2013010\u20134477", "5 5 5, 0 1 0, 4 4 7 7"),
        (
            "Two numbers: 555-0142 or (555) 010-4499.",
            "Two numbers: 5 5 5, 0 1 4 2 or 5 5 5, 0 1 0, 4 4 9 9.",
        ),
    ],
)
async def test_phone_numbers_in_speech_are_read_digit_by_digit(text, spoken):
    assert await speak_phone_numbers(text, "*") == spoken


@pytest.mark.parametrize(
    "text",
    [
        "On 2026-12-16 at 10:30",
        "It costs $120, or $1,500 for a new heater.",
        "A follow-up visit between 8 and 10.",
        "Pi is 3.1415926535",
        "A range of 100-2000 dollars",
        "Reference 123-4567-89",
        "Your code is 5550104477",
        "Already said: 5 5 5, 0 1 0, 4 4 7 7.",
    ],
)
async def test_other_numbers_in_speech_are_left_alone(text):
    assert await speak_phone_numbers(text, "*") == text


@pytest.mark.parametrize(
    ("text", "day"),
    [
        ("Can someone come tomorrow morning?", 9),
        ("Today, if you can.", 8),
        ("The day after tomorrow", 10),
        ("Friday would be great", 11),
        ("Tuesday", 15),  # today is a Tuesday: the next one
        ("Tomorrow. Actually, make it Thursday.", 10),
        ("I can't do tomorrow", None),
        ("Not on Friday, please", None),
        ("As soon as possible", None),
    ],
)
def test_the_day_a_caller_named(text, day):
    assert day_said(text, TODAY) == (day and date(2026, 12, day))


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        # Seen in a simulated call, with GPT-OSS's non-breaking hyphens.
        (
            "It's five\u2011five\u2011five, zero\u2011one\u2011four, "
            "four\u2011four\u2011seven\u2011seven.",
            "It's 5 5 5, 0 1 0, 4 4 7 7.",
        ),
        ("It's 5 5 5, 0 1 0, 4 4 7 7.", "It's 5 5 5, 0 1 0, 4 4 7 7."),
        ("On call: 5 5 5, 0 1 0, 4 4 9 9.", "On call: 5 5 5, 0 1 0, 4 4 9 9."),
        ("Yours is 5 5 5, 0 1 4, 2 2 3 3.", "Yours is 5 5 5, 0 1 4, 2 2 3 3."),
        # The caller's own number, close to the business's.
        ("Yours is 5 5 5, 0 1 0, 4 4 7 8.", "Yours is 5 5 5, 0 1 0, 4 4 7 8."),
        ("Between 8 and 10, for $150 to $450.", "Between 8 and 10, for $150 to $450."),
        ("One or two people, five at most.", "One or two people, five at most."),
    ],
)
async def test_the_businesss_own_number_is_said_right(text, spoken):
    right = own_numbers_right(
        "(555) 010-4477", "(555) 010-4499", said_by_caller=lambda digits: digits == "5550104478"
    )

    assert await right(text, "*") == spoken
