"""The simulated caller answers what Riley asked, in the words she really uses."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from simulated_call import ADDRESS, PHONE, Caller

FIRST = ["The first one works great for me."]


@pytest.mark.parametrize(
    ("riley", "reply"),
    [
        ("May I have your full name, please?", ["It's Daniel Miller."]),
        ("Oh no, I'm sorry. Who am I speaking with?", ["It's Daniel Miller."]),
        # Once answered with "the first time works for me": "your" holds "our".
        ("Could you provide your phone number, please?", PHONE),
        ("Thanks, Daniel. What's the best number to reach you?", PHONE),
        ("Could you tell me the address where you\u2019d like us to service?", ADDRESS),
        ("Thanks, Daniel. And what's the address, including the town?", ADDRESS),
        ("I have tomorrow between 8 and 10, or 10 and noon. Which works better?", FIRST),
        ("Let me read that back. Phone 5 5 5. Is that all correct?", ["Yes, that's all correct."]),
    ],
)
def test_the_caller_answers_what_was_asked(riley, reply):
    assert Caller("Daniel Miller").answer(riley) == reply


def test_the_caller_interrupts_once_then_picks_the_time():
    caller = Caller("Daniel Miller")

    assert "your number" in caller.interruption("I have tomorrow between 8 and 10")[0]
    assert caller.interruption("I have tomorrow between 8 and 10") is None
    assert "first time works" in caller.answer("Sure, it's 5 5 5, 0 1 0, 4 4 7 7.")[0]


def test_the_caller_repeats_when_riley_missed_it_and_stops_at_goodbye():
    caller = Caller("Daniel Miller")
    caller.answer("What's the best number to reach you?")

    assert caller.answer("Sorry, I'm having trouble on my end.") == PHONE
    assert caller.answer("Thanks for calling. Goodbye!") is None
    assert caller.done
