"""Bring your own key: provider selection, defaults and errors for every provider."""

import pytest

from receptionist.config import (
    API_KEY_VARS,
    SUPPORTED_LLM_PROVIDERS,
    SUPPORTED_STT_PROVIDERS,
    SUPPORTED_TTS_PROVIDERS,
    ConfigError,
    load_settings,
)

# Keys for the default providers that the case under test doesn't replace.
NO_GEMINI = {"STT_PROVIDER": "deepgram", "DEEPGRAM_API_KEY": "d"}

# (part, provider, key variable, other settings the provider needs, default model)
STT_CASES = [
    ("STT_PROVIDER", "deepgram", "DEEPGRAM_API_KEY", {}, "nova-3-general"),
    ("STT_PROVIDER", "groq", "GROQ_API_KEY", {}, "whisper-large-v3-turbo"),
]
LLM_CASES = [
    ("LLM_PROVIDER", "groq", "GROQ_API_KEY", {}, "openai/gpt-oss-120b"),
    ("LLM_PROVIDER", "openai", "OPENAI_API_KEY", {}, "gpt-4.1"),
    ("LLM_PROVIDER", "anthropic", "ANTHROPIC_API_KEY", {}, "claude-sonnet-4-6"),
]
TTS_CASES = [
    ("TTS_PROVIDER", "cartesia", "CARTESIA_API_KEY", {"CARTESIA_VOICE": "voice-id"}, None),
    ("TTS_PROVIDER", "elevenlabs", "ELEVENLABS_API_KEY", {"ELEVENLABS_VOICE": "voice-id"}, None),
    ("TTS_PROVIDER", "openai", "OPENAI_API_KEY", {}, None),
]
KEYED_CASES = STT_CASES + LLM_CASES + TTS_CASES


def _env(**values: str) -> dict[str, str]:
    return {"GOOGLE_API_KEY": "g", **values}


@pytest.mark.parametrize(("part", "provider", "key_var", "extra", "model"), KEYED_CASES)
def test_selected_provider_needs_its_key(part, provider, key_var, extra, model):
    with pytest.raises(ConfigError, match=f"{key_var} is not set, but {part}={provider} needs it"):
        load_settings(_env(**{part: provider}, **extra))


@pytest.mark.parametrize(("part", "provider", "key_var", "extra", "model"), KEYED_CASES)
def test_selected_provider_with_its_key(part, provider, key_var, extra, model):
    settings = load_settings(_env(**{part: provider.upper(), key_var: "k"}, **extra))

    attribute = part.removesuffix("_PROVIDER").lower() + "_provider"
    assert getattr(settings, attribute) == provider
    if part == "STT_PROVIDER":
        assert settings.stt_model == model
    elif part == "LLM_PROVIDER":
        assert settings.llm_model == model


def test_unselected_providers_need_no_keys():
    settings = load_settings({"GOOGLE_API_KEY": "g"})

    assert settings.groq_api_key is None
    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None
    assert settings.deepgram_api_key is None
    assert settings.elevenlabs_api_key is None


def test_google_key_is_only_needed_for_gemini():
    settings = load_settings(
        {
            "STT_PROVIDER": "deepgram",
            "DEEPGRAM_API_KEY": "d",
            "LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "o",
            "TTS_PROVIDER": "piper",
        }
    )

    assert settings.google_api_key is None
    assert settings.stt_provider == "deepgram"
    assert settings.llm_provider == "openai"


@pytest.mark.parametrize("part", ["STT_PROVIDER", "LLM_PROVIDER", "TTS_PROVIDER"])
def test_any_gemini_part_needs_the_google_key(part):
    env = {
        "STT_PROVIDER": "deepgram",
        "DEEPGRAM_API_KEY": "d",
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "o",
        part: "gemini",
    }

    with pytest.raises(ConfigError, match=f"GOOGLE_API_KEY is not set, but {part}=gemini"):
        load_settings(env)


def test_every_missing_key_is_named_at_once():
    with pytest.raises(ConfigError) as error:
        load_settings(
            {"STT_PROVIDER": "deepgram", "LLM_PROVIDER": "anthropic", "TTS_PROVIDER": "elevenlabs"}
        )

    message = str(error.value)
    assert "DEEPGRAM_API_KEY is not set, but STT_PROVIDER=deepgram needs it." in message
    assert "ANTHROPIC_API_KEY is not set, but LLM_PROVIDER=anthropic needs it." in message
    assert "ELEVENLABS_API_KEY is not set, but TTS_PROVIDER=elevenlabs needs it." in message
    assert "GOOGLE_API_KEY" not in message


def test_a_shared_key_is_named_once_for_every_part_that_uses_it():
    with pytest.raises(ConfigError) as error:
        load_settings(_env(STT_PROVIDER="groq", LLM_PROVIDER="groq"))

    message = str(error.value)
    assert message.count("GROQ_API_KEY") == 1
    assert "but STT_PROVIDER=groq and LLM_PROVIDER=groq need it" in message


def test_the_default_configuration_names_the_google_key():
    with pytest.raises(ConfigError) as error:
        load_settings({})

    assert str(error.value).startswith(
        "GOOGLE_API_KEY is not set, but STT_PROVIDER=gemini and LLM_PROVIDER=gemini need it."
    )


def test_one_key_serves_two_parts():
    settings = load_settings(_env(LLM_PROVIDER="openai", TTS_PROVIDER="openai", OPENAI_API_KEY="o"))

    assert settings.llm_provider == "openai"
    assert settings.tts_provider == "openai"


@pytest.mark.parametrize("value", ["nope", "whisper"])
def test_unknown_stt_provider_is_an_error(value):
    with pytest.raises(ConfigError, match="STT_PROVIDER"):
        load_settings(_env(STT_PROVIDER=value))


def test_every_hosted_provider_has_a_key_variable():
    hosted = set(SUPPORTED_STT_PROVIDERS + SUPPORTED_LLM_PROVIDERS + SUPPORTED_TTS_PROVIDERS)
    hosted -= {"piper", "openai-compatible"}

    assert hosted == set(API_KEY_VARS)


# --- Voices -----------------------------------------------------------------


def test_elevenlabs_needs_a_voice_id():
    with pytest.raises(ConfigError, match="TTS_PROVIDER=elevenlabs needs ELEVENLABS_VOICE"):
        load_settings(_env(TTS_PROVIDER="elevenlabs", ELEVENLABS_API_KEY="e"))


def test_openai_tts_has_a_default_voice():
    settings = load_settings(_env(TTS_PROVIDER="OpenAI", OPENAI_API_KEY="o"))

    assert settings.tts_voice == "marin"
    assert settings.openai_tts_model == "gpt-realtime-2.1-mini"


def test_elevenlabs_defaults():
    settings = load_settings(
        _env(TTS_PROVIDER="ElevenLabs", ELEVENLABS_API_KEY="e", ELEVENLABS_VOICE="voice-id")
    )

    assert settings.tts_voice == "voice-id"
    assert settings.elevenlabs_tts_model == "eleven_flash_v2_5"


# --- openai-compatible ------------------------------------------------------

COMPATIBLE = {
    "LLM_PROVIDER": "openai-compatible",
    "OPENAI_COMPATIBLE_BASE_URL": "http://localhost:11434/v1",
    "OPENAI_COMPATIBLE_MODEL": "llama3.2",
}


def test_openai_compatible_works_without_a_key():
    settings = load_settings(_env(**COMPATIBLE))

    assert settings.llm_provider == "openai-compatible"
    assert settings.llm_model == "llama3.2"
    assert settings.openai_compatible_base_url == "http://localhost:11434/v1"
    assert settings.openai_compatible_api_key is None


def test_openai_compatible_does_not_take_the_openai_key():
    settings = load_settings(_env(**COMPATIBLE, OPENAI_API_KEY="o"))

    assert settings.openai_compatible_api_key is None


def test_openai_compatible_key_and_case_insensitive_name():
    env = _env(**COMPATIBLE, OPENAI_COMPATIBLE_API_KEY="c")
    env["LLM_PROVIDER"] = "OpenAI-Compatible"
    settings = load_settings(env)

    assert settings.llm_provider == "openai-compatible"
    assert settings.openai_compatible_api_key == "c"


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("OPENAI_COMPATIBLE_BASE_URL", "needs OPENAI_COMPATIBLE_BASE_URL"),
        ("OPENAI_COMPATIBLE_MODEL", "needs OPENAI_COMPATIBLE_MODEL"),
    ],
)
def test_openai_compatible_needs_a_server_and_a_model(missing, message):
    env = _env(**COMPATIBLE)
    del env[missing]

    with pytest.raises(ConfigError, match=message):
        load_settings(env)


def test_openai_compatible_base_url_must_be_http():
    env = _env(**COMPATIBLE)
    env["OPENAI_COMPATIBLE_BASE_URL"] = "localhost:11434/v1"

    with pytest.raises(ConfigError, match="must start with http"):
        load_settings(env)


def test_openai_compatible_settings_are_ignored_for_other_providers():
    settings = load_settings({"GOOGLE_API_KEY": "g", "OPENAI_COMPATIBLE_BASE_URL": "nonsense"})

    assert settings.llm_provider == "gemini"


# --- Models and secrets -----------------------------------------------------


def test_model_overrides_from_env():
    settings = load_settings(
        _env(
            DEEPGRAM_STT_MODEL="nova-x",
            GROQ_STT_MODEL="whisper-x",
            OPENAI_LLM_MODEL="gpt-x",
            ANTHROPIC_LLM_MODEL="claude-x",
            ELEVENLABS_TTS_MODEL="eleven-x",
            OPENAI_TTS_MODEL="realtime-x",
        )
    )

    assert settings.deepgram_stt_model == "nova-x"
    assert settings.groq_stt_model == "whisper-x"
    assert settings.openai_llm_model == "gpt-x"
    assert settings.anthropic_llm_model == "claude-x"
    assert settings.elevenlabs_tts_model == "eleven-x"
    assert settings.openai_tts_model == "realtime-x"


def test_repr_never_contains_any_key_or_the_compatible_server():
    env = {
        "STT_PROVIDER": "deepgram",
        "LLM_PROVIDER": "openai-compatible",
        "TTS_PROVIDER": "elevenlabs",
        "ELEVENLABS_VOICE": "voice-id",
        "OPENAI_COMPATIBLE_BASE_URL": "https://user:secret-in-url@example.test/v1",
        "OPENAI_COMPATIBLE_MODEL": "some-model",
    }
    env.update({key_var: f"secret-{key_var}" for key_var in API_KEY_VARS.values()})
    env["OPENAI_COMPATIBLE_API_KEY"] = "secret-compatible"
    settings = load_settings(env)

    assert "secret" not in repr(settings)
    assert "secret" not in str(settings)
    assert "stt=deepgram/nova-3-general" in repr(settings)
    assert "llm=openai-compatible/some-model" in repr(settings)


GROQ = {**NO_GEMINI, "LLM_PROVIDER": "groq", "GROQ_API_KEY": "g"}


def test_groq_reasoning_effort_defaults_and_can_be_cleared():
    # GPT-OSS thinks less by default here; other models get Groq's default.
    assert load_settings(GROQ).groq_reasoning_effort == "low"
    qwen = {**GROQ, "GROQ_LLM_MODEL": "qwen/qwen3.8-27b"}
    assert load_settings(qwen).groq_reasoning_effort is None
    # Set but empty sends none, for a model that doesn't reason.
    assert load_settings({**GROQ, "GROQ_REASONING_EFFORT": " "}).groq_reasoning_effort is None
    assert load_settings({**GROQ, "GROQ_REASONING_EFFORT": "High"}).groq_reasoning_effort == "high"


def test_an_unknown_groq_reasoning_effort_is_named():
    with pytest.raises(ConfigError, match="GROQ_REASONING_EFFORT='max'"):
        load_settings({**GROQ, "GROQ_REASONING_EFFORT": "max"})
