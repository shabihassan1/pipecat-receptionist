"""Runtime settings, read from environment variables.

Everything that differs between environments (keys, providers, models, voice)
lives here, so the rest of the code never touches ``os.environ`` directly.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

LLMProvider = Literal["gemini", "groq"]
TTSProvider = Literal["gemini", "piper", "cartesia"]
SUPPORTED_LLM_PROVIDERS: tuple[LLMProvider, ...] = ("gemini", "groq")
SUPPORTED_TTS_PROVIDERS: tuple[TTSProvider, ...] = ("gemini", "piper", "cartesia")

# Cartesia has no default: its voices are ids you pick in the Cartesia playground.
# The Piper default is trained on public-domain recordings (LibriVox), so the voice
# carries no dataset restrictions. See "Third-party licenses" in the README.
DEFAULT_VOICES: dict[TTSProvider, str] = {"gemini": "Kore", "piper": "en_US-kristin-medium"}
DEFAULT_BUSINESS_FILE = Path(__file__).resolve().parent.parent / "data" / "business.yaml"


class ConfigError(ValueError):
    """Raised when the environment does not describe a usable configuration."""


@dataclass(frozen=True)
class Settings:
    """Everything the bot needs to build its services and prompt."""

    google_api_key: str
    llm_provider: LLMProvider = "gemini"
    tts_provider: TTSProvider = "piper"
    groq_api_key: str | None = None
    cartesia_api_key: str | None = None
    gemini_llm_model: str = "gemini-3.6-flash"
    # Tried once when the main Gemini model fails (a 503 "high demand", a
    # timeout). A different model has its own capacity, so it is a better bet
    # than asking the same one again. Empty disables the second attempt.
    gemini_fallback_llm_model: str | None = "gemini-3.5-flash-lite"
    # Seconds to wait for the LLM's first chunk (and between chunks) before
    # giving up on that attempt.
    llm_timeout_secs: float = 5.0
    # After the main Gemini model times out or returns a server error, how long
    # to ask the fallback first. Doubles while the main model keeps failing, up
    # to five minutes. 0 always asks the main model first.
    llm_cooldown_secs: float = 60.0
    groq_llm_model: str = "openai/gpt-oss-120b"
    stt_model: str = "gemini-3.5-transcribe-live"
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    voice_override: str | None = None
    # Piper speaking pace: below 1.0 is faster than the voice's natural pace.
    # None keeps the voice's own pace (en_US-kristin-medium speaks at about 170
    # words a minute, a natural phone pace).
    piper_length_scale: float | None = None
    business_file: Path = DEFAULT_BUSINESS_FILE

    @property
    def llm_model(self) -> str:
        """The model name for whichever LLM provider is active."""
        return self.groq_llm_model if self.llm_provider == "groq" else self.gemini_llm_model

    @property
    def tts_voice(self) -> str:
        """``TTS_VOICE`` if set, otherwise the active TTS provider's default voice."""
        return self.voice_override or DEFAULT_VOICES.get(self.tts_provider, "")

    def __repr__(self) -> str:
        # Keep keys out of logs and tracebacks.
        return (
            f"Settings(llm={self.llm_provider}/{self.llm_model}, stt={self.stt_model}, "
            f"tts={self.tts_provider}/{self.tts_voice}, business_file={self.business_file.name})"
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


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build ``Settings`` from an environment mapping (``os.environ`` by default).

    Raises:
        ConfigError: if a required key is missing, a provider is unknown, or a
            number is malformed.
    """
    env = os.environ if env is None else env

    def get(name: str) -> str | None:
        value = env.get(name, "").strip()
        return value or None

    google_api_key = get("GOOGLE_API_KEY")
    if not google_api_key:
        raise ConfigError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Gemini key."
        )

    llm_provider = _choice(get("LLM_PROVIDER"), "gemini", SUPPORTED_LLM_PROVIDERS, "LLM_PROVIDER")
    tts_provider = _choice(get("TTS_PROVIDER"), "piper", SUPPORTED_TTS_PROVIDERS, "TTS_PROVIDER")

    groq_api_key = get("GROQ_API_KEY")
    if llm_provider == "groq" and not groq_api_key:
        raise ConfigError("LLM_PROVIDER=groq needs GROQ_API_KEY to be set.")

    cartesia_api_key = get("CARTESIA_API_KEY")
    if tts_provider == "cartesia":
        if not cartesia_api_key:
            raise ConfigError("TTS_PROVIDER=cartesia needs CARTESIA_API_KEY to be set.")
        if not get("TTS_VOICE"):
            raise ConfigError(
                "TTS_PROVIDER=cartesia needs TTS_VOICE set to a Cartesia voice id "
                "(pick one at https://play.cartesia.ai)."
            )

    defaults = Settings(google_api_key="")
    fallback = env.get("GEMINI_FALLBACK_LLM_MODEL")
    cooldown = _number(get("LLM_COOLDOWN_SECS"), "LLM_COOLDOWN_SECS", allow_zero=True)
    return Settings(
        google_api_key=google_api_key,
        llm_provider=llm_provider,  # type: ignore[arg-type]
        tts_provider=tts_provider,  # type: ignore[arg-type]
        groq_api_key=groq_api_key,
        cartesia_api_key=cartesia_api_key,
        gemini_llm_model=get("GEMINI_LLM_MODEL") or defaults.gemini_llm_model,
        # Set but empty means "no fallback"; unset means the default.
        gemini_fallback_llm_model=(
            defaults.gemini_fallback_llm_model if fallback is None else (fallback.strip() or None)
        ),
        llm_timeout_secs=_number(get("LLM_TIMEOUT_SECS"), "LLM_TIMEOUT_SECS")
        or defaults.llm_timeout_secs,
        llm_cooldown_secs=cooldown if cooldown is not None else defaults.llm_cooldown_secs,
        groq_llm_model=get("GROQ_LLM_MODEL") or defaults.groq_llm_model,
        stt_model=get("GEMINI_STT_MODEL") or defaults.stt_model,
        gemini_tts_model=get("GEMINI_TTS_MODEL") or defaults.gemini_tts_model,
        voice_override=get("TTS_VOICE"),
        piper_length_scale=_number(get("PIPER_LENGTH_SCALE"), "PIPER_LENGTH_SCALE"),
        business_file=Path(get("BUSINESS_FILE") or defaults.business_file),
    )
