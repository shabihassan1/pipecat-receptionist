"""The factory picks the right classes. Constructing services opens no connections."""

import dataclasses

import pytest
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.piper.tts import PiperTTSService

from receptionist.config import Settings
from receptionist.resilience import ResilientGoogleLLMService
from receptionist.services import STT_FINAL_TRANSCRIPT_WAIT_SECS, build_llm, build_stt, build_tts

PROMPT = "You are a test receptionist."


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test-google", groq_api_key="test-groq")


def test_gemini_is_the_default_llm(settings):
    llm = build_llm(settings, PROMPT)

    assert isinstance(llm, GoogleLLMService)
    assert llm._settings.model == settings.gemini_llm_model
    assert llm._settings.system_instruction == PROMPT


def test_gemini_llm_recovers_through_the_fallback_model(settings):
    llm = build_llm(settings, PROMPT)

    assert isinstance(llm, ResilientGoogleLLMService)
    assert llm.attempt_models() == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert llm._stream_idle_timeout_secs == settings.llm_timeout_secs


def test_without_a_fallback_the_main_model_is_retried(settings):
    llm = build_llm(dataclasses.replace(settings, gemini_fallback_llm_model=None), PROMPT)

    assert llm.attempt_models() == ["gemini-3.6-flash", "gemini-3.6-flash"]


def test_groq_provider_builds_groq_llm(settings):
    llm = build_llm(dataclasses.replace(settings, llm_provider="groq"), PROMPT)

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
    assert tts.init_settings.voice == "en_US-amy-medium"


def _record_init(self, *, settings, **_):
    self.init_settings = settings
