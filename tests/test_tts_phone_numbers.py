"""The voice is given phone numbers digit by digit; the conversation keeps them as written."""

from pipecat.frames.frames import (
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSTextFrame,
)
from pipecat.tests.utils import run_test
from voice_harness import TimedSilentTTS

from receptionist.booking.speech import speak_phone_numbers


class RecordingTTS(TimedSilentTTS):
    """The silent test voice, keeping the text it was asked to say."""

    def __init__(self) -> None:
        super().__init__()
        self.said: list[str] = []

    async def run_tts(self, text: str, context_id: str):
        self.said.append(text)
        async for frame in super().run_tts(text, context_id):
            yield frame


async def test_the_voice_reads_the_business_number_digit_by_digit():
    tts = RecordingTTS()
    tts.add_text_transformer(speak_phone_numbers)  # as build_tts does

    down, _ = await run_test(
        tts,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("You can reach us at (555) 010-4477. "),
            LLMTextFrame("Anything else?"),
            LLMFullResponseEndFrame(),
        ],
    )

    said = " ".join(tts.said)
    assert "5 5 5, 0 1 0, 4 4 7 7" in said
    assert "(555) 010-4477" not in said
    # The text that goes on to the conversation keeps the number as the LLM wrote it.
    assert "(555) 010-4477" in " ".join(f.text for f in down if isinstance(f, TTSTextFrame))
