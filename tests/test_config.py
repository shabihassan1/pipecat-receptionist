from pathlib import Path

import pytest

from receptionist.config import (
    DEFAULT_BOOKING_DB,
    DEFAULT_BUSINESS_FILE,
    ConfigError,
    load_settings,
)


def test_defaults_to_gemini():
    settings = load_settings({"GOOGLE_API_KEY": "test-key"})

    assert settings.stt_provider == "gemini"
    assert settings.stt_model == "gemini-3.5-transcribe-live"
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == settings.gemini_llm_model
    assert settings.llm_model == "gemini-3.6-flash"
    assert settings.gemini_fallback_llm_model == "gemini-3.5-flash-lite"
    assert settings.tts_provider == "piper"
    assert settings.tts_voice == "en_US-kristin-medium"
    assert settings.piper_length_scale is None
    assert settings.business_file == DEFAULT_BUSINESS_FILE
    assert settings.booking_db == DEFAULT_BOOKING_DB


def test_missing_google_key_is_an_error():
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        load_settings({})


def test_blank_google_key_is_an_error():
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        load_settings({"GOOGLE_API_KEY": "   "})


def test_provider_is_case_insensitive():
    settings = load_settings({"GOOGLE_API_KEY": "g", "LLM_PROVIDER": "GROQ", "GROQ_API_KEY": "q"})

    assert settings.llm_provider == "groq"
    assert settings.llm_model == settings.groq_llm_model


def test_unknown_provider_is_an_error():
    with pytest.raises(ConfigError, match="not supported"):
        load_settings({"GOOGLE_API_KEY": "g", "LLM_PROVIDER": "nope"})


def test_gemini_tts_has_its_own_default_voice():
    settings = load_settings({"GOOGLE_API_KEY": "g", "TTS_PROVIDER": "Gemini"})

    assert settings.tts_provider == "gemini"
    assert settings.tts_voice == "Kore"


def test_unknown_tts_provider_is_an_error():
    with pytest.raises(ConfigError, match="TTS_PROVIDER"):
        load_settings({"GOOGLE_API_KEY": "g", "TTS_PROVIDER": "nope"})


def test_groq_needs_its_key():
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        load_settings({"GOOGLE_API_KEY": "g", "LLM_PROVIDER": "groq"})


def test_overrides_from_env():
    settings = load_settings(
        {
            "GOOGLE_API_KEY": "g",
            "GEMINI_LLM_MODEL": "gemini-3.5-flash",
            "PIPER_VOICE": "en_US-ljspeech-medium",
            "BUSINESS_FILE": "other.yaml",
            "BOOKING_DB": "elsewhere/calendar.db",
        }
    )

    assert settings.llm_model == "gemini-3.5-flash"
    assert settings.tts_voice == "en_US-ljspeech-medium"
    assert settings.business_file == Path("other.yaml")
    assert settings.booking_db == Path("elsewhere/calendar.db")


def test_cartesia_needs_its_key():
    with pytest.raises(ConfigError, match="CARTESIA_API_KEY"):
        load_settings({"GOOGLE_API_KEY": "g", "TTS_PROVIDER": "cartesia", "CARTESIA_VOICE": "v"})


def test_cartesia_needs_a_voice_id():
    with pytest.raises(ConfigError, match="TTS_PROVIDER=cartesia needs CARTESIA_VOICE"):
        load_settings({"GOOGLE_API_KEY": "g", "TTS_PROVIDER": "cartesia", "CARTESIA_API_KEY": "c"})


def test_cartesia_with_key_and_voice():
    settings = load_settings(
        {
            "GOOGLE_API_KEY": "g",
            "TTS_PROVIDER": "Cartesia",
            "CARTESIA_API_KEY": "c",
            "CARTESIA_VOICE": "voice-id",
        }
    )

    assert settings.tts_provider == "cartesia"
    assert settings.cartesia_api_key == "c"
    assert settings.tts_voice == "voice-id"


def test_fallback_model_can_be_changed_or_disabled():
    changed = load_settings({"GOOGLE_API_KEY": "g", "GEMINI_FALLBACK_LLM_MODEL": "gemini-x"})
    disabled = load_settings({"GOOGLE_API_KEY": "g", "GEMINI_FALLBACK_LLM_MODEL": ""})

    assert changed.gemini_fallback_llm_model == "gemini-x"
    assert disabled.gemini_fallback_llm_model is None


def test_numbers_from_env():
    settings = load_settings(
        {"GOOGLE_API_KEY": "g", "PIPER_LENGTH_SCALE": "0.9", "LLM_TIMEOUT_SECS": "4"}
    )

    assert settings.piper_length_scale == 0.9
    assert settings.llm_timeout_secs == 4.0


def test_llm_cooldown_defaults_to_a_minute_and_can_be_turned_off():
    default = load_settings({"GOOGLE_API_KEY": "g"})
    changed = load_settings({"GOOGLE_API_KEY": "g", "LLM_COOLDOWN_SECS": "30"})
    off = load_settings({"GOOGLE_API_KEY": "g", "LLM_COOLDOWN_SECS": "0"})

    assert default.llm_cooldown_secs == 60.0
    assert changed.llm_cooldown_secs == 30.0
    assert off.llm_cooldown_secs == 0.0


@pytest.mark.parametrize("value", ["soon", "-5"])
def test_bad_llm_cooldown_is_an_error(value):
    with pytest.raises(ConfigError, match="LLM_COOLDOWN_SECS"):
        load_settings({"GOOGLE_API_KEY": "g", "LLM_COOLDOWN_SECS": value})


@pytest.mark.parametrize("value", ["fast", "0", "-1"])
def test_bad_numbers_are_errors(value):
    with pytest.raises(ConfigError, match="PIPER_LENGTH_SCALE"):
        load_settings({"GOOGLE_API_KEY": "g", "PIPER_LENGTH_SCALE": value})


def test_repr_never_contains_keys():
    settings = load_settings(
        {
            "GOOGLE_API_KEY": "secret-google",
            "LLM_PROVIDER": "groq",
            "GROQ_API_KEY": "secret-groq",
            "TTS_PROVIDER": "cartesia",
            "CARTESIA_API_KEY": "secret-cartesia",
            "CARTESIA_VOICE": "voice-id",
        }
    )

    assert "secret" not in repr(settings)
    assert "secret" not in str(settings)
