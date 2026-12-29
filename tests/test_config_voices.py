"""Each TTS provider has its own voice setting, so switching providers is safe."""

import pytest

from receptionist.config import VOICE_VARS, ConfigError, Settings, load_settings
from receptionist.services import build_tts

ALL_VOICES = {
    "PIPER_VOICE": "en_US-ljspeech-medium",
    "CARTESIA_VOICE": "cartesia-voice-id",
    "ELEVENLABS_VOICE": "elevenlabs-voice-id",
    "OPENAI_TTS_VOICE": "cedar",
    "GEMINI_TTS_VOICE": "Puck",
}
KEYS = {
    "GOOGLE_API_KEY": "g",
    "CARTESIA_API_KEY": "c",
    "ELEVENLABS_API_KEY": "e",
    "OPENAI_API_KEY": "o",
}


@pytest.mark.parametrize(("provider", "voice_var"), VOICE_VARS.items())
def test_each_provider_uses_only_its_own_voice(provider, voice_var):
    settings = load_settings({**KEYS, **ALL_VOICES, "TTS_PROVIDER": provider})

    assert settings.tts_voice == ALL_VOICES[voice_var]


@pytest.mark.parametrize(
    ("provider", "default"),
    [("piper", "en_US-kristin-medium"), ("openai", "marin"), ("gemini", "Kore")],
)
def test_another_providers_voice_never_leaks_into_the_default(provider, default):
    # The trap this fixes: a Cartesia voice id set for Cartesia used to reach
    # Piper as soon as TTS_PROVIDER changed.
    env = {**KEYS, "CARTESIA_VOICE": "cartesia-voice-id", "ELEVENLABS_VOICE": "el-voice-id"}
    settings = load_settings({**env, "TTS_PROVIDER": provider})

    assert settings.tts_voice == default


def test_switching_to_piper_builds_piper_with_its_own_voice(monkeypatch):
    from pipecat.services.piper.tts import PiperTTSService

    monkeypatch.setattr(PiperTTSService, "__init__", _record_init)
    settings = load_settings(
        {**KEYS, "CARTESIA_VOICE": "cartesia-voice-id", "TTS_PROVIDER": "piper"}
    )

    assert build_tts(settings).init_settings.voice == "en_US-kristin-medium"


@pytest.mark.parametrize(("provider", "voice_var"), VOICE_VARS.items())
def test_tts_voice_is_retired_with_the_exact_rename(provider, voice_var):
    env = {**KEYS, **ALL_VOICES, "TTS_PROVIDER": provider, "TTS_VOICE": "secret-voice-value"}

    with pytest.raises(ConfigError) as error:
        load_settings(env)

    message = str(error.value)
    assert f"Rename TTS_VOICE to {voice_var}, the voice setting for TTS_PROVIDER={provider}" in (
        message
    )
    assert "secret-voice-value" not in message


def test_tts_voice_rename_follows_the_default_provider():
    with pytest.raises(ConfigError, match="Rename TTS_VOICE to PIPER_VOICE"):
        load_settings({"GOOGLE_API_KEY": "g", "TTS_VOICE": "en_US-lessac-medium"})


def test_an_empty_tts_voice_is_ignored():
    settings = load_settings({"GOOGLE_API_KEY": "g", "TTS_VOICE": "  "})

    assert settings.tts_voice == "en_US-kristin-medium"


def test_providers_without_a_default_voice_have_none():
    assert Settings(tts_provider="cartesia").tts_voice == ""
    assert Settings(tts_provider="elevenlabs").tts_voice == ""


def test_the_cartesia_mood_and_pace_come_from_the_environment():
    settings = load_settings({**KEYS, "CARTESIA_EMOTION": "affectionate", "CARTESIA_SPEED": "0.95"})

    assert (settings.cartesia_emotion, settings.cartesia_speed) == ("affectionate", 0.95)


@pytest.mark.parametrize("speed", ["0.5", "2", "fast"])
def test_a_cartesia_pace_it_would_refuse_fails_at_startup(speed):
    with pytest.raises(ConfigError, match="CARTESIA_SPEED"):
        load_settings({**KEYS, "CARTESIA_SPEED": speed})


@pytest.mark.parametrize(
    ("env", "backup"),
    [
        ({"TTS_PROVIDER": "gemini"}, "piper"),
        ({"TTS_PROVIDER": "piper"}, None),
        ({"TTS_PROVIDER": "gemini", "TTS_FALLBACK_PROVIDER": ""}, None),
        ({"TTS_PROVIDER": "piper", "TTS_FALLBACK_PROVIDER": "Gemini"}, "gemini"),
    ],
)
def test_the_backup_voice_is_the_local_one_unless_told_otherwise(env, backup):
    assert load_settings({**KEYS, **env}).tts_fallback_provider == backup


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TTS_PROVIDER": "gemini", "TTS_FALLBACK_PROVIDER": "gemini"}, "same as TTS_PROVIDER"),
        ({"TTS_FALLBACK_PROVIDER": "siri"}, "TTS_FALLBACK_PROVIDER"),
        ({"TTS_FALLBACK_PROVIDER": "cartesia"}, "CARTESIA_VOICE"),
    ],
)
def test_a_backup_voice_that_cant_work_fails_at_startup(env, message):
    with pytest.raises(ConfigError, match=message):
        load_settings({**KEYS, **env})


def _record_init(self, *, settings, **_):
    self.init_settings = settings
    self._text_transforms = []
