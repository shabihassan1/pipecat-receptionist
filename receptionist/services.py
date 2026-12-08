"""Builds the speech-to-text, LLM and text-to-speech services from settings.

The LLM and TTS are the parts most likely to change (latency, cost, quota), so
they are chosen by ``LLM_PROVIDER`` and ``TTS_PROVIDER`` at runtime. Adding a
provider means adding one builder to a table; nothing else in the bot changes.
"""

from __future__ import annotations

from collections.abc import Callable

from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from receptionist.config import LLMProvider, Settings, TTSProvider
from receptionist.resilience import ResilientGoogleLLMService

# Gemini 3.8 TTS models take a style note separately from the spoken text.
TTS_STYLE = "A friendly, calm small-business receptionist on the phone. Natural pace."


# How long after the caller stops speaking to wait for the final transcript of
# what they said last. Pipecat's default for Gemini is 0.60 s, but this model's
# final transcripts arrive about 0.65 to 0.70 s after speech ends. When an
# utterance comes back in two parts ("My name is John." ... "John Rogers"), the
# 0.60 s wait ran out between them: the turn ended with only the first part,
# then the second part started a new turn and interrupted the reply. Gemini
# marks every final transcript as finalized, which ends the turn at once, so a
# longer wait only matters in that case and adds no delay to ordinary turns.
STT_FINAL_TRANSCRIPT_WAIT_SECS = 1.0


def build_stt(settings: Settings) -> GeminiSTTService:
    """Streaming speech-to-text on the Gemini Live API."""
    return GeminiSTTService(
        api_key=settings.google_api_key,
        ttfs_p99_latency=STT_FINAL_TRANSCRIPT_WAIT_SECS,
        settings=GeminiSTTService.Settings(
            model=settings.stt_model,
            languages=[Language.EN_US],
        ),
    )


def _build_gemini_tts(settings: Settings) -> TTSService:
    # Gemini API backend (an API key), not Google Cloud Text-to-Speech.
    return GeminiTTSService(
        api_key=settings.google_api_key,
        settings=GeminiTTSService.Settings(
            model=settings.gemini_tts_model,
            voice=settings.tts_voice,
            language=Language.EN_US,
            prompt=TTS_STYLE,
        ),
    )


def _build_piper_tts(settings: Settings) -> TTSService:
    # Runs locally on the CPU, with no key or quota. Downloads the voice (about
    # 60 MB for a "medium" voice) on first use.
    return PiperTTSService(
        settings=PiperTTSService.Settings(
            voice=settings.tts_voice, length_scale=settings.piper_length_scale
        )
    )


def _build_cartesia_tts(settings: Settings) -> TTSService:
    # Cartesia's streaming websocket API: hosted, low latency, needs a key.
    if not settings.cartesia_api_key:
        raise ValueError("The cartesia provider needs CARTESIA_API_KEY.")
    if not settings.tts_voice:
        raise ValueError("The cartesia provider needs TTS_VOICE set to a Cartesia voice id.")
    return CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(voice=settings.tts_voice, language=Language.EN),
    )


_TTS_BUILDERS: dict[TTSProvider, Callable[[Settings], TTSService]] = {
    "gemini": _build_gemini_tts,
    "piper": _build_piper_tts,
    "cartesia": _build_cartesia_tts,
}


def build_tts(settings: Settings) -> TTSService:
    """Build the text-to-speech service for ``settings.tts_provider``."""
    try:
        builder = _TTS_BUILDERS[settings.tts_provider]
    except KeyError:
        raise ValueError(f"Unknown TTS provider: {settings.tts_provider!r}") from None
    return builder(settings)


def _build_gemini_llm(settings: Settings, system_prompt: str) -> LLMService:
    # A GoogleLLMService that retries a failed request on a fallback model,
    # asks the fallback first for a while after the main model fails, and if
    # every attempt fails says a short apology instead of going silent. See
    # receptionist/resilience.py for why Pipecat's own service needs this.
    return ResilientGoogleLLMService(
        api_key=settings.google_api_key,
        fallback_model=settings.gemini_fallback_llm_model,
        cooldown_secs=settings.llm_cooldown_secs,
        stream_idle_timeout_secs=settings.llm_timeout_secs,
        settings=ResilientGoogleLLMService.Settings(
            model=settings.gemini_llm_model,
            system_instruction=system_prompt,
        ),
    )


def _build_groq_llm(settings: Settings, system_prompt: str) -> LLMService:
    if not settings.groq_api_key:
        raise ValueError("The groq provider needs GROQ_API_KEY.")
    return GroqLLMService(
        api_key=settings.groq_api_key,
        settings=GroqLLMService.Settings(
            model=settings.groq_llm_model,
            system_instruction=system_prompt,
        ),
    )


_LLM_BUILDERS: dict[LLMProvider, Callable[[Settings, str], LLMService]] = {
    "gemini": _build_gemini_llm,
    "groq": _build_groq_llm,
}


def build_llm(settings: Settings, system_prompt: str) -> LLMService:
    """Build the LLM for ``settings.llm_provider`` with the given system prompt."""
    try:
        builder = _LLM_BUILDERS[settings.llm_provider]
    except KeyError:
        raise ValueError(f"Unknown LLM provider: {settings.llm_provider!r}") from None
    return builder(settings, system_prompt)
