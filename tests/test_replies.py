"""A reply ends at its first question, whatever the model says after it."""

import pytest
from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
)
from pipecat.tests.utils import run_test

from receptionist.replies import OneQuestion


async def spoken(*replies: list[str]) -> list[str]:
    """What gets through of each reply, given as the model's text pieces."""
    frames = []
    for pieces in replies:
        frames += [LLMFullResponseStartFrame(), *map(LLMTextFrame, pieces)]
        frames.append(LLMFullResponseEndFrame())
    down, _ = await run_test(OneQuestion(), frames_to_send=frames)
    out: list[str] = []
    for frame in down:
        if isinstance(frame, LLMFullResponseStartFrame):
            out.append("")
        elif isinstance(frame, LLMTextFrame):
            out[-1] += frame.text
    assert sum(isinstance(f, LLMFullResponseEndFrame) for f in down) == len(replies)
    return out


@pytest.mark.parametrize(
    ("pieces", "heard"),
    [
        # Both from simulated calls on 2026-12-29.
        (
            ["Could you please give me the digits again? ", "Sure, my phone number is 5 5 5."],
            "Could you please give me the digits again?",
        ),
        (
            ["Can you give me your phone number, ", "please? Could you", " provide the address?"],
            "Can you give me your phone number, please?",
        ),
        # A stumble, then the real answer: live, the caller heard only "Good good ?".
        (
            [
                "Good good ?I\u00a0...",
                "\u00a0...\u00a0... \n\nGood news, I have tomorrow ",
                "at 8. OK?",
            ],
            "Good news, I have tomorrow at 8. OK?",
        ),
        (["That's $1.50 a foot. ", "Anything else? Bye."], "That's $1.50 a foot. Anything else?"),
        (["Let me check... ", "Yes, we do"], "Let me check... Yes, we do"),
        (["A visit is $89. ", "Shall I book one?"], "A visit is $89. Shall I book one?"),
        (["We open at seven. ", "Saturdays at eight."], "We open at seven. Saturdays at eight."),
    ],
)
async def test_a_reply_ends_at_its_first_question(pieces, heard):
    assert [reply.strip() for reply in await spoken(pieces)] == [heard]


async def test_the_next_reply_starts_afresh():
    assert await spoken(["Your name? Dana."], ["Thanks. Your number?"]) == [
        "Your name?",
        "Thanks. Your number?",
    ]


async def test_fixed_speech_is_left_alone():
    read_back = "Phone 5 5 5, 0 1 4, 2 2 3 3. Is that right? Take your time."
    down, _ = await run_test(OneQuestion(), frames_to_send=[TTSSpeakFrame(read_back)])

    assert [f.text for f in down if isinstance(f, TTSSpeakFrame)] == [read_back]
