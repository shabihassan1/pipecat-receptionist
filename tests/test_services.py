"""The factory picks the right classes. Constructing services opens no connections."""

import dataclasses

import pytest
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.piper.tts import PiperTTSService

from receptionist.booking.speech import speak_phone_numbers
from receptionist.config import Settings
from receptionist.resilience import FallbackLLM, model_name
from receptionist.services import STT_FINAL_TRANSCRIPT_WAIT_SECS, build_llm, build_stt, build_tts

PROMPT = "You are a test receptionist."


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-google", groq_api_key="test-groq")


def test_gemini_is_the_default_llm(settings):
    llm = build_llm(settings, PROMPT).llms[0]

    assert isinstance(llm, GoogleLLMService)
    assert llm._settings.model == settings.gemini_llm_model
    assert llm._settings.system_instruction == PROMPT


def test_gemini_llm_recovers_through_the_fallback_model(settings):
    llm = build_llm(settings, PROMPT)

    assert isinstance(llm, FallbackLLM)
    assert [model_name(m) for m in llm.attempt_order()] == [
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]
    assert all(m._settings.system_instruction == PROMPT for m in llm.llms)
    assert llm._timeout_secs == settings.llm_timeout_secs
    assert llm._cooldown_secs == settings.llm_cooldown_secs
    # FallbackLLM times the attempts out; Pipecat's own stream timeout is off.
    assert all(m._stream_idle_timeout_secs is None for m in llm.llms)


def test_without_a_fallback_model_gemini_is_asked_alone(settings):
    llm = build_llm(dataclasses.replace(settings, gemini_fallback_llm_model=None), PROMPT)

    assert [model_name(m) for m in llm.llms] == ["gemini-3.6-flash"]


def test_groq_provider_builds_groq_llm(settings):
    llm = build_llm(dataclasses.replace(settings, llm_provider="groq"), PROMPT).llms[0]

    assert isinstance(llm, GroqLLMService)
    assert llm._settings.model == settings.groq_llm_model
    assert llm._settings.system_instruction == PROMPT


def test_groq_without_key_fails(settings):
    no_key = dataclasses.replace(settings, llm_provider="groq", groq_api_key=None)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        build_llm(no_key, PROMPT)


def test_unknown_provider_fails(settings):
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        build_llm(dataclasses.replace(settings, llm_provider="nope"), PROMPT)  # type: ignore[arg-type]


def test_stt_uses_gemini(settings):
    stt = build_stt(settings)

    assert isinstance(stt, GeminiSTTService)
    assert stt._settings.model == settings.stt_model


def test_stt_waits_long_enough_for_a_late_final_transcript(settings):
    stt = build_stt(settings)

    # Pipecat's default (0.60 s) is shorter than this model's measured latency.
    assert stt._ttfs_p99_latency == STT_FINAL_TRANSCRIPT_WAIT_SECS
    assert STT_FINAL_TRANSCRIPT_WAIT_SECS > 0.7


def test_gemini_tts_provider_builds_gemini_tts(settings):
    tts = build_tts(dataclasses.replace(settings, tts_provider="gemini"))

    assert isinstance(tts, GeminiTTSService)
    assert tts._settings.model == settings.gemini_tts_model
    assert tts._settings.voice == "Kore"


def test_piper_is_the_default_tts(settings, monkeypatch):
    # Skip the voice download and model load; only the selection is under test.
    monkeypatch.setattr(PiperTTSService, "__init__", _record_init)
    tts = build_tts(settings)

    assert isinstance(tts, PiperTTSService)
    assert tts.init_settings.voice == "en_US-kristin-medium"
    assert tts.init_settings.length_scale is None


def test_piper_pace_is_passed_through(settings, monkeypatch):
    monkeypatch.setattr(PiperTTSService, "__init__", _record_init)
    tts = build_tts(dataclasses.replace(settings, piper_length_scale=0.9))

    assert tts.init_settings.length_scale == 0.9


def test_cartesia_provider_builds_cartesia_tts(settings):
    cartesia = dataclasses.replace(
        settings, tts_provider="cartesia", cartesia_api_key="test-cartesia", cartesia_voice="v-1"
    )
    tts = build_tts(cartesia)

    assert isinstance(tts, CartesiaTTSService)
    assert tts._settings.voice == "v-1"
    assert tts._api_key == "test-cartesia"


def test_the_cartesia_voice_can_be_given_a_mood_and_a_pace(settings):
    plain = dataclasses.replace(
        settings, tts_provider="cartesia", cartesia_api_key="c", cartesia_voice="v-1"
    )
    warm = dataclasses.replace(plain, cartesia_emotion="affectionate", cartesia_speed=0.95)

    style = build_tts(warm)._settings.generation_config

    assert (style.emotion, style.speed) == ("affectionate", 0.95)
    assert build_tts(plain)._settings.generation_config is None


def test_cartesia_without_key_fails(settings):
    no_key = dataclasses.replace(settings, tts_provider="cartesia", cartesia_voice="v-1")

    with pytest.raises(ValueError, match="CARTESIA_API_KEY"):
        build_tts(no_key)


def test_cartesia_without_voice_fails(settings):
    no_voice = dataclasses.replace(settings, tts_provider="cartesia", cartesia_api_key="c")

    with pytest.raises(ValueError, match="CARTESIA_VOICE"):
        build_tts(no_voice)


def _record_init(self, *, settings, **_):
    self.init_settings = settings
    self._text_transforms = []


@pytest.mark.parametrize(
    ("provider", "extra"),
    [
        ("piper", {}),
        ("gemini", {}),
        ("cartesia", {"cartesia_api_key": "c", "cartesia_voice": "v-1"}),
        ("elevenlabs", {"elevenlabs_api_key": "e", "elevenlabs_voice": "v-1"}),
        ("openai", {"openai_api_key": "o"}),
    ],
)
def test_every_voice_reads_phone_numbers_digit_by_digit(settings, monkeypatch, provider, extra):
    monkeypatch.setattr(PiperTTSService, "__init__", _record_init)
    tts = build_tts(dataclasses.replace(settings, tts_provider=provider, **extra))

    assert ("*", speak_phone_numbers) in tts._text_transforms
