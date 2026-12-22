"""LLM_FALLBACK_PROVIDER: another provider for the same call when the main LLM fails."""

import dataclasses

import pytest

from receptionist.config import ConfigError, Settings, load_settings
from receptionist.resilience import model_name
from receptionist.services import build_llm


def _env(**values: str) -> dict[str, str]:
    return {"GOOGLE_API_KEY": "g", **values}


def test_there_is_no_fallback_provider_by_default():
    settings = load_settings(_env())

    assert settings.llm_fallback_provider is None
    assert settings.fallback_llm_model is None
    assert settings.llm_chain == (
        ("gemini", "gemini-3.6-flash"),
        ("gemini", "gemini-3.5-flash-lite"),
    )


def test_a_fallback_provider_uses_its_own_model_setting():
    settings = load_settings(
        _env(LLM_FALLBACK_PROVIDER="Groq", GROQ_API_KEY="q", GROQ_LLM_MODEL="qwen/qwen3.8-27b")
    )

    assert settings.llm_fallback_provider == "groq"
    assert settings.fallback_llm_model == "qwen/qwen3.8-27b"
    assert settings.llm_chain == (
        ("gemini", "gemini-3.6-flash"),
        ("gemini", "gemini-3.5-flash-lite"),
        ("groq", "qwen/qwen3.8-27b"),
    )


def test_empty_means_no_fallback_provider():
    assert load_settings(_env(LLM_FALLBACK_PROVIDER="")).llm_fallback_provider is None


def test_the_fallback_provider_needs_its_key():
    with pytest.raises(
        ConfigError, match="GROQ_API_KEY is not set, but LLM_FALLBACK_PROVIDER=groq"
    ):
        load_settings(_env(LLM_FALLBACK_PROVIDER="groq"))


def test_an_unknown_fallback_provider_is_named():
    with pytest.raises(ConfigError, match="LLM_FALLBACK_PROVIDER='nope'"):
        load_settings(_env(LLM_FALLBACK_PROVIDER="nope"))


def test_the_same_provider_and_model_is_no_fallback():
    with pytest.raises(ConfigError, match=r"same model \(openai/gpt-oss-120b\)"):
        load_settings(_env(LLM_PROVIDER="groq", LLM_FALLBACK_PROVIDER="groq", GROQ_API_KEY="q"))


def test_the_same_provider_with_another_model_is_a_fallback():
    settings = load_settings(
        _env(
            LLM_PROVIDER="groq",
            LLM_FALLBACK_PROVIDER="groq",
            LLM_FALLBACK_MODEL="qwen/qwen3.8-27b",
            GROQ_API_KEY="q",
        )
    )

    assert settings.llm_chain == (
        ("groq", "openai/gpt-oss-120b"),
        ("groq", "qwen/qwen3.8-27b"),
    )
    # Each Groq model gets its own reasoning default: "low" is GPT-OSS's.
    assert settings.groq_reasoning_effort == "low"
    assert settings.groq_fallback_reasoning_effort is None


def test_a_fallback_model_needs_a_fallback_provider():
    with pytest.raises(ConfigError, match="LLM_FALLBACK_PROVIDER isn't"):
        load_settings(_env(LLM_FALLBACK_MODEL="gpt-4.1"))


def test_an_openai_compatible_fallback_needs_its_server():
    with pytest.raises(ConfigError, match="LLM_FALLBACK_PROVIDER=openai-compatible needs"):
        load_settings(_env(LLM_FALLBACK_PROVIDER="openai-compatible"))


def test_an_openai_compatible_fallback_can_name_its_model_here():
    settings = load_settings(
        _env(
            LLM_FALLBACK_PROVIDER="openai-compatible",
            LLM_FALLBACK_MODEL="llama3.3",
            OPENAI_COMPATIBLE_BASE_URL="http://localhost:11434/v1",
        )
    )

    assert settings.fallback_llm_model == "llama3.3"


def test_gemini_as_fallback_isnt_repeated():
    settings = Settings(
        llm_provider="gemini",
        gemini_fallback_llm_model="gemini-3.5-flash-lite",
        llm_fallback_provider="gemini",
        llm_fallback_model="gemini-3.5-flash-lite",
    )

    assert settings.llm_chain == (
        ("gemini", "gemini-3.6-flash"),
        ("gemini", "gemini-3.5-flash-lite"),
    )


def test_geminis_lighter_model_follows_it_as_the_fallback_provider_too():
    settings = load_settings(
        _env(LLM_PROVIDER="groq", LLM_FALLBACK_PROVIDER="gemini", GROQ_API_KEY="q")
    )

    assert settings.llm_chain == (
        ("groq", "openai/gpt-oss-120b"),
        ("gemini", "gemini-3.6-flash"),
        ("gemini", "gemini-3.5-flash-lite"),
    )


def test_an_empty_gemini_fallback_model_skips_it_as_the_fallback_provider_too():
    settings = load_settings(
        _env(
            LLM_PROVIDER="groq",
            LLM_FALLBACK_PROVIDER="gemini",
            GROQ_API_KEY="q",
            GEMINI_FALLBACK_LLM_MODEL="",
        )
    )

    assert settings.llm_chain == (("groq", "openai/gpt-oss-120b"), ("gemini", "gemini-3.6-flash"))


def test_repr_names_the_fallback_but_no_key():
    settings = load_settings(_env(LLM_FALLBACK_PROVIDER="groq", GROQ_API_KEY="secret-groq"))

    assert "llm_fallback=groq/openai/gpt-oss-120b" in repr(settings)
    assert "secret" not in repr(settings)


# --- The chain it builds -------------------------------------------------------------


@pytest.fixture
def settings() -> Settings:
    return Settings(
        google_api_key="test-google",
        groq_api_key="test-groq",
        anthropic_api_key="test-anthropic",
        llm_fallback_provider="groq",
    )


def test_the_chain_is_built_in_order(settings):
    llm = build_llm(settings, "prompt")

    assert [model_name(m) for m in llm.llms] == [
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "openai/gpt-oss-120b",
    ]
    assert all(m._settings.system_instruction == "prompt" for m in llm.llms)
    # The Groq fixes apply to Groq as a fallback too.
    assert llm.llms[2].supports_developer_role is True
    assert llm.llms[2]._settings.reasoning_effort == settings.groq_reasoning_effort


def test_an_llm_with_another_after_it_doesnt_retry_on_its_own(settings):
    # The OpenAI SDK retries a 429 for up to about 20 s, in silence. With a
    # fallback, it fails at once so the fallback can answer.
    groq_first = dataclasses.replace(
        settings, llm_provider="groq", llm_fallback_provider="anthropic"
    )
    groq, anthropic = build_llm(groq_first, "prompt").llms

    assert groq._client.max_retries == 0
    # The last LLM keeps its SDK's retries: there is nothing else to ask.
    assert anthropic._client.max_retries == 2


def test_alone_an_llm_keeps_its_sdks_retries(settings):
    alone = dataclasses.replace(settings, llm_provider="groq", llm_fallback_provider=None)

    assert build_llm(alone, "prompt").llms[0]._client.max_retries == 2
