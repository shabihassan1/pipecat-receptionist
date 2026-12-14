"""Bring your own key: each provider's builder picks the right Pipecat class and settings.

Constructing services opens no connections.
"""

import dataclasses

import pytest
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.services.stt_latency import DEEPGRAM_TTFS_P99, GROQ_TTFS_P99

from receptionist.config import Settings
from receptionist.resilience import FallbackLLM
from receptionist.services import (
    NO_API_KEY,
    STT_FINAL_TRANSCRIPT_WAIT_SECS,
    TTS_STYLE,
    build_llm,
    build_stt,
    build_tts,
)

PROMPT = "You are a test receptionist."
DEFAULTS = Settings()


def main_llm(settings: Settings, prompt: str):
    """The main LLM service of the chain the settings build."""
    return build_llm(settings, prompt).llms[0]


@pytest.fixture
def settings() -> Settings:
    return Settings(
        google_api_key="test-google",
        groq_api_key="test-groq",
        deepgram_api_key="test-deepgram",
        openai_api_key="test-openai",
        anthropic_api_key="test-anthropic",
        elevenlabs_api_key="test-elevenlabs",
    )


# --- Speech-to-text ---------------------------------------------------------


def test_deepgram_stt(settings):
    stt = build_stt(dataclasses.replace(settings, stt_provider="deepgram"))

    assert isinstance(stt, DeepgramSTTService)
    assert stt._settings.model == "nova-3-general"


def test_groq_stt(settings):
    stt = build_stt(dataclasses.replace(settings, stt_provider="groq"))

    assert isinstance(stt, GroqSTTService)
    assert stt._settings.model == "whisper-large-v3-turbo"


def test_stt_model_override(settings):
    stt = build_stt(
        dataclasses.replace(settings, stt_provider="deepgram", deepgram_stt_model="nova-x")
    )

    assert stt._settings.model == "nova-x"


def test_the_longer_transcript_wait_is_for_gemini_only(settings):
    gemini = build_stt(settings)
    deepgram = build_stt(dataclasses.replace(settings, stt_provider="deepgram"))
    groq = build_stt(dataclasses.replace(settings, stt_provider="groq"))

    assert isinstance(gemini, GeminiSTTService)
    assert gemini._ttfs_p99_latency == STT_FINAL_TRANSCRIPT_WAIT_SECS
    # The others keep Pipecat's measured values.
    assert deepgram._ttfs_p99_latency == DEEPGRAM_TTFS_P99
    assert groq._ttfs_p99_latency == GROQ_TTFS_P99


@pytest.mark.parametrize(
    ("provider", "key_field", "key_var"),
    [
        ("gemini", "google_api_key", "GOOGLE_API_KEY"),
        ("deepgram", "deepgram_api_key", "DEEPGRAM_API_KEY"),
        ("groq", "groq_api_key", "GROQ_API_KEY"),
    ],
)
def test_stt_without_key_fails(settings, provider, key_field, key_var):
    no_key = dataclasses.replace(settings, stt_provider=provider, **{key_field: None})

    with pytest.raises(ValueError, match=key_var):
        build_stt(no_key)


def test_unknown_stt_provider_fails(settings):
    with pytest.raises(ValueError, match="Unknown STT provider"):
        build_stt(dataclasses.replace(settings, stt_provider="nope"))  # type: ignore[arg-type]


# --- LLM --------------------------------------------------------------------


def test_openai_llm(settings):
    llm = main_llm(dataclasses.replace(settings, llm_provider="openai"), PROMPT)

    assert isinstance(llm, OpenAILLMService)
    assert llm._settings.model == "gpt-4.1"
    assert llm._settings.system_instruction == PROMPT
    assert llm._client.api_key == "test-openai"
    assert str(llm._client.base_url).startswith("https://api.openai.com/")


def test_anthropic_llm(settings):
    llm = main_llm(dataclasses.replace(settings, llm_provider="anthropic"), PROMPT)

    assert isinstance(llm, AnthropicLLMService)
    assert llm._settings.model == "claude-sonnet-4-6"
    assert llm._settings.system_instruction == PROMPT
    assert llm._client.api_key == "test-anthropic"


def test_every_provider_gets_the_fallback_layer(settings):
    # Alone, it still times out a stalled request and apologizes for it.
    for provider in ("groq", "openai", "anthropic"):
        llm = build_llm(dataclasses.replace(settings, llm_provider=provider), PROMPT)
        assert isinstance(llm, FallbackLLM)
        assert len(llm.llms) == 1
        assert llm._timeout_secs == settings.llm_timeout_secs


@pytest.fixture
def compatible(settings) -> Settings:
    return dataclasses.replace(
        settings,
        llm_provider="openai-compatible",
        openai_compatible_base_url="http://localhost:11434/v1",
        openai_compatible_model="llama3.2",
    )


def test_openai_compatible_llm(compatible):
    llm = main_llm(compatible, PROMPT)

    assert isinstance(llm, OpenAILLMService)
    assert llm._settings.model == "llama3.2"
    assert llm._settings.system_instruction == PROMPT
    assert str(llm._client.base_url) == "http://localhost:11434/v1/"


def test_openai_compatible_without_a_key_never_sends_the_openai_key(compatible, monkeypatch):
    # The OpenAI client would read OPENAI_API_KEY from the environment.
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    llm = main_llm(compatible, PROMPT)

    assert llm._client.api_key == NO_API_KEY
    assert llm._client.api_key not in ("env-openai-key", "test-openai")


def test_openai_compatible_sends_step_instructions_as_user_messages(compatible):
    # The call flow sends each step's instructions as a "developer" message, a
    # role many OpenAI-compatible servers don't accept.
    assert main_llm(compatible, PROMPT).supports_developer_role is False


def test_openai_itself_keeps_the_developer_role(settings):
    assert main_llm(
        dataclasses.replace(settings, llm_provider="openai"), PROMPT
    ).supports_developer_role


def test_openai_compatible_with_a_key(compatible):
    llm = main_llm(dataclasses.replace(compatible, openai_compatible_api_key="c"), PROMPT)

    assert llm._client.api_key == "c"


@pytest.mark.parametrize(
    ("field", "var"),
    [
        ("openai_compatible_base_url", "OPENAI_COMPATIBLE_BASE_URL"),
        ("openai_compatible_model", "OPENAI_COMPATIBLE_MODEL"),
    ],
)
def test_openai_compatible_needs_a_server_and_a_model(compatible, field, var):
    with pytest.raises(ValueError, match=var):
        main_llm(dataclasses.replace(compatible, **{field: None}), PROMPT)


@pytest.mark.parametrize(
    ("provider", "key_field", "key_var"),
    [
        ("gemini", "google_api_key", "GOOGLE_API_KEY"),
        ("openai", "openai_api_key", "OPENAI_API_KEY"),
        ("anthropic", "anthropic_api_key", "ANTHROPIC_API_KEY"),
    ],
)
def test_llm_without_key_fails(settings, provider, key_field, key_var):
    no_key = dataclasses.replace(settings, llm_provider=provider, **{key_field: None})

    with pytest.raises(ValueError, match=key_var):
        main_llm(no_key, PROMPT)


# --- Text-to-speech ---------------------------------------------------------


def test_elevenlabs_tts(settings):
    tts = build_tts(
        dataclasses.replace(settings, tts_provider="elevenlabs", elevenlabs_voice="v-1")
    )

    assert isinstance(tts, ElevenLabsTTSService)
    assert tts._settings.voice == "v-1"
    assert tts._settings.model == "eleven_flash_v2_5"
    assert tts._api_key == "test-elevenlabs"


def test_elevenlabs_without_voice_fails(settings):
    with pytest.raises(ValueError, match="ELEVENLABS_VOICE"):
        build_tts(dataclasses.replace(settings, tts_provider="elevenlabs"))


def test_openai_tts_uses_the_realtime_service(settings):
    tts = build_tts(dataclasses.replace(settings, tts_provider="openai"))

    assert isinstance(tts, OpenAIRealtimeTTSService)
    assert tts._settings.model == "gpt-realtime-2.1-mini"
    assert tts._settings.voice == "marin"
    assert tts._settings.instructions == TTS_STYLE
    assert tts._api_key == "test-openai"


@pytest.mark.parametrize(
    ("provider", "key_field", "key_var"),
    [
        ("elevenlabs", "elevenlabs_api_key", "ELEVENLABS_API_KEY"),
        ("openai", "openai_api_key", "OPENAI_API_KEY"),
        ("gemini", "google_api_key", "GOOGLE_API_KEY"),
    ],
)
def test_tts_without_key_fails(settings, provider, key_field, key_var):
    no_key = dataclasses.replace(
        settings, tts_provider=provider, elevenlabs_voice="v-1", **{key_field: None}
    )

    with pytest.raises(ValueError, match=key_var):
        build_tts(no_key)


# --- Defaults ---------------------------------------------------------------


def test_defaults_match_pipecats_own():
    """Our model and voice defaults are Pipecat's. This fails if Pipecat changes them."""
    assert OpenAILLMService(api_key="k")._settings.model == DEFAULTS.openai_llm_model
    assert AnthropicLLMService(api_key="k")._settings.model == DEFAULTS.anthropic_llm_model
    assert DeepgramSTTService(api_key="k")._settings.model == DEFAULTS.deepgram_stt_model
    assert GroqSTTService(api_key="k")._settings.model == DEFAULTS.groq_stt_model
    assert ElevenLabsTTSService(api_key="k")._settings.model == DEFAULTS.elevenlabs_tts_model
    openai_tts = OpenAIRealtimeTTSService(api_key="k")
    assert openai_tts._settings.model == DEFAULTS.openai_tts_model
    assert openai_tts._settings.voice == DEFAULTS.openai_tts_voice


@pytest.mark.parametrize("effort", ["low", None])
def test_groq_gets_its_reasoning_effort(settings, effort):
    llm = main_llm(
        dataclasses.replace(settings, llm_provider="groq", groq_reasoning_effort=effort), "prompt"
    )

    assert llm._settings.reasoning_effort == effort


@pytest.mark.parametrize(
    ("model", "developer"), [("openai/gpt-oss-120b", True), ("qwen/qwen3.8-27b", False)]
)
def test_groq_sends_developer_messages_only_to_models_that_take_them(settings, model, developer):
    groq = dataclasses.replace(settings, llm_provider="groq", groq_llm_model=model)

    assert main_llm(groq, "prompt").supports_developer_role is developer
