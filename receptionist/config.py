"""Runtime settings, read from environment variables.

Everything that differs between environments (keys, providers, models, voice)
lives here, so the rest of the code never touches ``os.environ`` directly.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

STTProvider = Literal["gemini", "deepgram", "groq"]
LLMProvider = Literal["gemini", "groq", "openai", "anthropic", "openai-compatible"]
TTSProvider = Literal["piper", "cartesia", "gemini", "elevenlabs", "openai"]
SUPPORTED_STT_PROVIDERS: tuple[STTProvider, ...] = ("gemini", "deepgram", "groq")
SUPPORTED_LLM_PROVIDERS: tuple[LLMProvider, ...] = (
    "gemini",
    "groq",
    "openai",
    "anthropic",
    "openai-compatible",
)
SUPPORTED_TTS_PROVIDERS: tuple[TTSProvider, ...] = (
    "piper",
    "cartesia",
    "gemini",
    "elevenlabs",
    "openai",
)

# The variable that holds each hosted provider's API key. Only the providers
# selected for STT, LLM and TTS need theirs. Piper runs locally and needs none;
# an openai-compatible server may not check keys, so its key is optional.
API_KEY_VARS: dict[str, str] = {
    "gemini": "GOOGLE_API_KEY",
    "groq": "GROQ_API_KEY",
    "deepgram": "DEEPGRAM_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "cartesia": "CARTESIA_API_KEY",
    "elevenlabs": "ELEVENLABS_API_KEY",
}

# The variable that holds each TTS provider's voice. Each provider has its own,
# so switching TTS_PROVIDER never hands one provider another provider's voice.
VOICE_VARS: dict[TTSProvider, str] = {
    "piper": "PIPER_VOICE",
    "cartesia": "CARTESIA_VOICE",
    "elevenlabs": "ELEVENLABS_VOICE",
    "openai": "OPENAI_TTS_VOICE",
    "gemini": "GEMINI_TTS_VOICE",
}
# Where to find a voice id for the providers that have no default voice.
VOICE_ID_SOURCES: dict[TTSProvider, str] = {
    "cartesia": "a Cartesia voice id (pick one at https://play.cartesia.ai)",
    "elevenlabs": "an ElevenLabs voice id (copy one from https://elevenlabs.io/app/voice-library)",
}
DEFAULT_BUSINESS_FILE = Path(__file__).resolve().parent.parent / "data" / "business.yaml"
# The booking calendar. Created on first run; *.db files are git-ignored.
DEFAULT_BOOKING_DB = Path(__file__).resolve().parent.parent / "data" / "bookings.db"


class ConfigError(ValueError):
    """Raised when the environment does not describe a usable configuration."""


@dataclass(frozen=True)
class Settings:
    """Everything the bot needs to build its services and prompt."""

    stt_provider: STTProvider = "gemini"
    llm_provider: LLMProvider = "gemini"
    tts_provider: TTSProvider = "piper"

    # API keys. Only the selected providers' keys are required.
    google_api_key: str | None = None
    groq_api_key: str | None = None
    deepgram_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    cartesia_api_key: str | None = None
    elevenlabs_api_key: str | None = None
    # Optional: local servers such as Ollama usually don't check it.
    openai_compatible_api_key: str | None = None

    # Speech-to-text models. The non-Gemini defaults are Pipecat's own.
    # The older gemini-3.5-transcribe-live hears "five five five" as "5", so a
    # phone number with repeated digits could never be completed.
    gemini_stt_model: str = "gemini-transcribe-live-1"
    deepgram_stt_model: str = "nova-3-general"
    groq_stt_model: str = "whisper-large-v3-turbo"

    # The LLM provider asked when the main one fails (a timeout, a server
    # error, a 429), on the same call. None: no other provider. It uses that
    # provider's own key and model settings, or llm_fallback_model if set.
    llm_fallback_provider: LLMProvider | None = None
    llm_fallback_model: str | None = None

    # LLMs. The OpenAI and Anthropic defaults are Pipecat's own.
    gemini_llm_model: str = "gemini-3.6-flash"
    # Tried when the main Gemini model fails (a 503 "high demand", a timeout),
    # whether Gemini is the main provider or the fallback. A different model has
    # its own capacity and its own free-tier quota, so it is a better bet than
    # asking the same one again. Empty disables it.
    gemini_fallback_llm_model: str | None = "gemini-3.5-flash-lite"
    # Seconds to wait for the LLM's first words (and between them) before
    # giving up on that attempt and asking the next LLM. Every provider.
    llm_timeout_secs: float = 5.0
    # After an LLM times out or returns a server error, how long to ask the
    # next one first. Doubles while it keeps failing, up to five minutes. 0
    # always asks the main LLM first. A 429 rests it as long as it says, or five
    # minutes.
    llm_cooldown_secs: float = 60.0
    groq_llm_model: str = "openai/gpt-oss-120b"
    # How long a Groq reasoning model thinks before it answers: "low",
    # "medium" or "high" for GPT-OSS, "none" or "default" for Qwen. None sends
    # nothing, so Groq's own default for the model applies. Unset, GPT-OSS
    # models get "low" (see GPT_OSS_REASONING_EFFORT) and others None.
    groq_reasoning_effort: str | None = None
    # The same, for a Groq fallback whose model differs from groq_llm_model.
    groq_fallback_reasoning_effort: str | None = None
    openai_llm_model: str = "gpt-4.1"
    anthropic_llm_model: str = "claude-sonnet-4-6"
    # Any server with an OpenAI-style chat completions API. Both are required
    # when it is selected: there is no sensible default server or model.
    openai_compatible_base_url: str | None = None
    openai_compatible_model: str | None = None

    # The voice that takes over when the main one fails, for the rest of the
    # call. None: Riley goes silent if it does.
    tts_fallback_provider: TTSProvider | None = None

    # Text-to-speech. The ElevenLabs and OpenAI defaults are Pipecat's own.
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    elevenlabs_tts_model: str = "eleven_flash_v2_5"
    openai_tts_model: str = "gpt-realtime-2.1-mini"
    # Voices, one per provider. Cartesia and ElevenLabs have no default: their
    # voices are ids you pick in their own voice libraries. OpenAI's default is
    # Pipecat's. The Piper default is trained on public-domain recordings
    # (LibriVox), so the voice carries no dataset restrictions. See "Third-party
    # licenses" in the README.
    piper_voice: str = "en_US-kristin-medium"
    cartesia_voice: str | None = None
    # How the Cartesia voice speaks: an emotion such as "affectionate" or
    # "content", and a pace (1.0 is the voice's own; 0.6 to 1.5). None: neither.
    cartesia_emotion: str | None = None
    cartesia_speed: float | None = None
    elevenlabs_voice: str | None = None
    openai_tts_voice: str = "marin"
    gemini_tts_voice: str = "Kore"
    # Piper speaking pace: below 1.0 is faster than the voice's natural pace.
    # None keeps the voice's own pace (en_US-kristin-medium speaks at about 170
    # words a minute, a natural phone pace).
    piper_length_scale: float | None = None

    business_file: Path = DEFAULT_BUSINESS_FILE
    booking_db: Path = DEFAULT_BOOKING_DB

    @property
    def stt_model(self) -> str:
        """The model name for whichever STT provider is active."""
        models = {
            "gemini": self.gemini_stt_model,
            "deepgram": self.deepgram_stt_model,
            "groq": self.groq_stt_model,
        }
        return models.get(self.stt_provider, "")

    def provider_llm_model(self, provider: str) -> str:
        """The model a provider's own setting names, such as GROQ_LLM_MODEL for groq."""
        models = {
            "gemini": self.gemini_llm_model,
            "groq": self.groq_llm_model,
            "openai": self.openai_llm_model,
            "anthropic": self.anthropic_llm_model,
            "openai-compatible": self.openai_compatible_model or "",
        }
        return models.get(provider, "")

    @property
    def llm_model(self) -> str:
        """The model name for whichever LLM provider is active."""
        return self.provider_llm_model(self.llm_provider)

    @property
    def fallback_llm_model(self) -> str | None:
        """The fallback provider's model, or None without a fallback provider."""
        if self.llm_fallback_provider is None:
            return None
        return self.llm_fallback_model or self.provider_llm_model(self.llm_fallback_provider)

    @property
    def llm_chain(self) -> tuple[tuple[LLMProvider, str], ...]:
        """The LLMs to ask, in order, as (provider, model): the main one first.

        The main provider's model, then the fallback provider's. Wherever
        Gemini is, its lighter model comes right after: each Gemini model has
        a quota of its own. A model already in the chain isn't repeated.
        """
        chain: list[tuple[LLMProvider, str]] = [(self.llm_provider, self.llm_model)]
        if self.llm_provider == "gemini" and self.gemini_fallback_llm_model:
            chain.append(("gemini", self.gemini_fallback_llm_model))
        if self.llm_fallback_provider is not None:
            chain.append((self.llm_fallback_provider, self.fallback_llm_model or ""))
            if self.llm_fallback_provider == "gemini" and self.gemini_fallback_llm_model:
                chain.append(("gemini", self.gemini_fallback_llm_model))
        return tuple(dict.fromkeys(chain))

    @property
    def tts_voice(self) -> str:
        """The voice for whichever TTS provider is active ("" if it has none)."""
        voices = {
            "piper": self.piper_voice,
            "cartesia": self.cartesia_voice,
            "elevenlabs": self.elevenlabs_voice,
            "openai": self.openai_tts_voice,
            "gemini": self.gemini_tts_voice,
        }
        return voices.get(self.tts_provider) or ""

    def __repr__(self) -> str:
        # Keep keys out of logs and tracebacks. The openai-compatible base URL
        # is left out too: a URL can carry credentials.
        fallback = (
            f", llm_fallback={self.llm_fallback_provider}/{self.fallback_llm_model}"
            if self.llm_fallback_provider
            else ""
        )
        return (
            f"Settings(stt={self.stt_provider}/{self.stt_model}, "
            f"llm={self.llm_provider}/{self.llm_model}{fallback}, "
            f"tts={self.tts_provider}/{self.tts_voice}"
            f"{f' (backup {self.tts_fallback_provider})' if self.tts_fallback_provider else ''}, "
            f"business_file={self.business_file.name})"
        )


def _choice(value: str | None, default: str, allowed: tuple[str, ...], name: str) -> str:
    choice = (value or default).lower()
    if choice not in allowed:
        raise ConfigError(f"{name}={choice!r} is not supported. Use one of: {', '.join(allowed)}.")
    return choice


def _number(value: str | None, name: str, *, allow_zero: bool = False) -> float | None:
    """Parse an optional positive number (or zero, if allowed); ``None`` when unset."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        raise ConfigError(f"{name}={value!r} is not a number.") from None
    if number < 0 or (number == 0 and not allow_zero):
        limit = "zero or more" if allow_zero else "greater than zero"
        raise ConfigError(f"{name} must be {limit}, not {value!r}.")
    return number


def _tts_fallback(env: Mapping[str, str], main: str) -> str | None:
    """The backup voice: the local one unless told otherwise, so a call is never silent."""
    name = "TTS_FALLBACK_PROVIDER"
    value = env.get(name)
    if value is None:
        return None if main == "piper" else "piper"
    if not value.strip():
        return None
    backup = _choice(value.strip(), "", SUPPORTED_TTS_PROVIDERS, name)
    if backup == main:
        raise ConfigError(
            f"{name}={backup} is the same as TTS_PROVIDER. Pick another, or leave it empty."
        )
    voice_var = VOICE_VARS[backup]  # type: ignore[index]
    if backup in ("cartesia", "elevenlabs") and not env.get(voice_var, "").strip():
        raise ConfigError(f"{voice_var} is not set, but {name}={backup} needs it.")
    return backup


def _cartesia_speed(value: str | None) -> float | None:
    speed = _number(value, "CARTESIA_SPEED")
    if speed is not None and not 0.6 <= speed <= 1.5:
        raise ConfigError(f"CARTESIA_SPEED must be from 0.6 to 1.5, not {value!r}.")
    return speed


GROQ_REASONING_EFFORTS = ("none", "default", "low", "medium", "high")

# GPT-OSS on Groq thinks before every answer, by default for a while: in a
# live call, 3.0 s of a 3.7 s wait for the first words. At "low" it answered
# in 0.5 to 0.9 s and still called the right tools (2026-12-09).
GPT_OSS_REASONING_EFFORT = "low"


def _groq_reasoning_effort(env: Mapping[str, str], model: str) -> str | None:
    """GROQ_REASONING_EFFORT: unset means the model's default here; set but empty sends nothing."""
    value = env.get("GROQ_REASONING_EFFORT")
    if value is None:
        return GPT_OSS_REASONING_EFFORT if model.startswith("openai/gpt-oss") else None
    value = value.strip().lower()
    if not value:
        return None
    if value not in GROQ_REASONING_EFFORTS:
        raise ConfigError(
            f"GROQ_REASONING_EFFORT={value!r} is not supported. Use one of: "
            f"{', '.join(GROQ_REASONING_EFFORTS)}, or leave it empty to send none."
        )
    return value


def _check_api_keys(selected: Mapping[str, str], get: Callable[[str], str | None]) -> None:
    """Raise one ``ConfigError`` naming every key the selected providers need but lack."""
    missing: dict[str, list[str]] = {}
    for part, provider in selected.items():
        key_var = API_KEY_VARS.get(provider)
        if key_var and not get(key_var):
            missing.setdefault(key_var, []).append(f"{part}={provider}")
    if not missing:
        return
    problems = [
        f"{key_var} is not set, but {' and '.join(users)} {'needs' if len(users) == 1 else 'need'}"
        " it."
        for key_var, users in missing.items()
    ]
    raise ConfigError(
        " ".join(problems)
        + " Copy .env.example to .env and add the key, or choose another provider."
    )


def _check_openai_compatible(var: str, base_url: str | None, model: str | None) -> None:
    """Raise if the openai-compatible provider, selected by ``var``, lacks its server or model."""
    if not base_url:
        raise ConfigError(
            f"{var}=openai-compatible needs OPENAI_COMPATIBLE_BASE_URL, the server's "
            "OpenAI-style API address, for example http://localhost:11434/v1 (Ollama) or "
            "https://openrouter.ai/api/v1 (OpenRouter)."
        )
    if not base_url.startswith(("http://", "https://")):
        raise ConfigError(
            "OPENAI_COMPATIBLE_BASE_URL must start with http:// or https://, "
            "for example http://localhost:11434/v1."
        )
    if not model:
        raise ConfigError(
            f"{var}=openai-compatible needs OPENAI_COMPATIBLE_MODEL, the model name "
            "as that server knows it."
        )


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build ``Settings`` from an environment mapping (``os.environ`` by default).

    Raises:
        ConfigError: if a selected provider's key or required setting is
            missing, a provider is unknown, or a number is malformed.
    """
    env = os.environ if env is None else env

    def get(name: str) -> str | None:
        value = env.get(name, "").strip()
        return value or None

    stt_provider = _choice(get("STT_PROVIDER"), "gemini", SUPPORTED_STT_PROVIDERS, "STT_PROVIDER")
    llm_provider = _choice(get("LLM_PROVIDER"), "gemini", SUPPORTED_LLM_PROVIDERS, "LLM_PROVIDER")
    tts_provider = _choice(get("TTS_PROVIDER"), "piper", SUPPORTED_TTS_PROVIDERS, "TTS_PROVIDER")

    voice_var = VOICE_VARS[tts_provider]  # type: ignore[index]
    if get("TTS_VOICE"):
        # Retired: one shared voice meant a provider switch handed, say, a
        # Cartesia voice id to Piper. The value is never shown.
        others = ", ".join(var for var in VOICE_VARS.values() if var != voice_var)
        raise ConfigError(
            "TTS_VOICE is no longer used: each TTS provider now has its own voice setting, "
            "so switching TTS_PROVIDER can't hand one provider another provider's voice. "
            f"Rename TTS_VOICE to {voice_var}, the voice setting for "
            f"TTS_PROVIDER={tts_provider}. The others are {others}."
        )

    fallback_provider = get("LLM_FALLBACK_PROVIDER")
    if fallback_provider is not None:
        fallback_provider = _choice(
            fallback_provider, "", SUPPORTED_LLM_PROVIDERS, "LLM_FALLBACK_PROVIDER"
        )
    fallback_model = get("LLM_FALLBACK_MODEL")
    if fallback_model and not fallback_provider:
        raise ConfigError(
            "LLM_FALLBACK_MODEL is set, but LLM_FALLBACK_PROVIDER isn't. Set "
            "LLM_FALLBACK_PROVIDER to the provider that serves that model."
        )

    selected = {"STT_PROVIDER": stt_provider, "LLM_PROVIDER": llm_provider}
    if fallback_provider:
        selected["LLM_FALLBACK_PROVIDER"] = fallback_provider
    selected["TTS_PROVIDER"] = tts_provider
    tts_fallback = _tts_fallback(env, tts_provider)
    if tts_fallback:
        selected["TTS_FALLBACK_PROVIDER"] = tts_fallback
    _check_api_keys(selected, get)

    voice_source = VOICE_ID_SOURCES.get(tts_provider)  # type: ignore[arg-type]
    if voice_source and not get(voice_var):
        raise ConfigError(f"TTS_PROVIDER={tts_provider} needs {voice_var} set to {voice_source}.")

    base_url = get("OPENAI_COMPATIBLE_BASE_URL")
    compatible_model = get("OPENAI_COMPATIBLE_MODEL")
    if llm_provider == "openai-compatible":
        _check_openai_compatible("LLM_PROVIDER", base_url, compatible_model)
    if fallback_provider == "openai-compatible":
        _check_openai_compatible(
            "LLM_FALLBACK_PROVIDER", base_url, fallback_model or compatible_model
        )

    defaults = Settings()
    groq_model = get("GROQ_LLM_MODEL") or defaults.groq_llm_model
    fallback = env.get("GEMINI_FALLBACK_LLM_MODEL")
    cooldown = _number(get("LLM_COOLDOWN_SECS"), "LLM_COOLDOWN_SECS", allow_zero=True)
    settings = Settings(
        stt_provider=stt_provider,  # type: ignore[arg-type]
        llm_provider=llm_provider,  # type: ignore[arg-type]
        tts_provider=tts_provider,  # type: ignore[arg-type]
        llm_fallback_provider=fallback_provider,  # type: ignore[arg-type]
        llm_fallback_model=fallback_model,
        tts_fallback_provider=tts_fallback,  # type: ignore[arg-type]
        google_api_key=get("GOOGLE_API_KEY"),
        groq_api_key=get("GROQ_API_KEY"),
        deepgram_api_key=get("DEEPGRAM_API_KEY"),
        openai_api_key=get("OPENAI_API_KEY"),
        anthropic_api_key=get("ANTHROPIC_API_KEY"),
        cartesia_api_key=get("CARTESIA_API_KEY"),
        elevenlabs_api_key=get("ELEVENLABS_API_KEY"),
        openai_compatible_api_key=get("OPENAI_COMPATIBLE_API_KEY"),
        gemini_stt_model=get("GEMINI_STT_MODEL") or defaults.gemini_stt_model,
        deepgram_stt_model=get("DEEPGRAM_STT_MODEL") or defaults.deepgram_stt_model,
        groq_stt_model=get("GROQ_STT_MODEL") or defaults.groq_stt_model,
        gemini_llm_model=get("GEMINI_LLM_MODEL") or defaults.gemini_llm_model,
        # Set but empty means "no fallback"; unset means the default.
        gemini_fallback_llm_model=(
            defaults.gemini_fallback_llm_model if fallback is None else (fallback.strip() or None)
        ),
        llm_timeout_secs=_number(get("LLM_TIMEOUT_SECS"), "LLM_TIMEOUT_SECS")
        or defaults.llm_timeout_secs,
        llm_cooldown_secs=cooldown if cooldown is not None else defaults.llm_cooldown_secs,
        groq_llm_model=groq_model,
        groq_reasoning_effort=_groq_reasoning_effort(env, groq_model),
        groq_fallback_reasoning_effort=(
            _groq_reasoning_effort(env, fallback_model)
            if fallback_provider == "groq" and fallback_model
            else None
        ),
        openai_llm_model=get("OPENAI_LLM_MODEL") or defaults.openai_llm_model,
        anthropic_llm_model=get("ANTHROPIC_LLM_MODEL") or defaults.anthropic_llm_model,
        openai_compatible_base_url=base_url,
        openai_compatible_model=compatible_model,
        gemini_tts_model=get("GEMINI_TTS_MODEL") or defaults.gemini_tts_model,
        elevenlabs_tts_model=get("ELEVENLABS_TTS_MODEL") or defaults.elevenlabs_tts_model,
        openai_tts_model=get("OPENAI_TTS_MODEL") or defaults.openai_tts_model,
        piper_voice=get("PIPER_VOICE") or defaults.piper_voice,
        cartesia_voice=get("CARTESIA_VOICE"),
        cartesia_emotion=get("CARTESIA_EMOTION") or None,
        cartesia_speed=_cartesia_speed(get("CARTESIA_SPEED")),
        elevenlabs_voice=get("ELEVENLABS_VOICE"),
        openai_tts_voice=get("OPENAI_TTS_VOICE") or defaults.openai_tts_voice,
        gemini_tts_voice=get("GEMINI_TTS_VOICE") or defaults.gemini_tts_voice,
        piper_length_scale=_number(get("PIPER_LENGTH_SCALE"), "PIPER_LENGTH_SCALE"),
        business_file=Path(get("BUSINESS_FILE") or defaults.business_file),
        booking_db=Path(get("BOOKING_DB") or defaults.booking_db),
    )
    if fallback_provider == llm_provider and settings.fallback_llm_model == settings.llm_model:
        raise ConfigError(
            f"LLM_FALLBACK_PROVIDER={fallback_provider} is the same as LLM_PROVIDER, with the "
            f"same model ({settings.llm_model}), so it can't stand in when that model fails. "
            "Set LLM_FALLBACK_MODEL to another of that provider's models, or choose another "
            "provider."
        )
    return settings
