"""Builds the speech-to-text, LLM and text-to-speech services from settings.

Each part is chosen at runtime by ``STT_PROVIDER``, ``LLM_PROVIDER`` and
``TTS_PROVIDER``, so people can use the providers they already pay for. Adding
a provider means adding one builder to a table; nothing else in the bot changes.
"""

from __future__ import annotations

from collections.abc import Callable

from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.tts import GeminiTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.tts import OpenAIRealtimeTTSService
from pipecat.services.piper.tts import PiperTTSService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language

from receptionist.config import LLMProvider, Settings, STTProvider, TTSProvider
from receptionist.resilience import ResilientGoogleLLMService

# Gemini 3.8 TTS models and OpenAI's Realtime TTS take a style note separately
# from the spoken text.
TTS_STYLE = "A friendly, calm small-business receptionist on the phone. Natural pace."

# How long after the caller stops speaking to wait for the final transcript of
# what they said last. Gemini STT only. Pipecat's default for Gemini is 0.60 s,
# but this model's final transcripts arrive about 0.65 to 0.70 s after speech
# ends. When an utterance comes back in two parts ("My name is John." ... "John
# Rogers"), the 0.60 s wait ran out between them: the turn ended with only the
# first part, then the second part started a new turn and interrupted the
# reply. Gemini marks every final transcript as finalized, which ends the turn
# at once, so a longer wait only matters in that case and adds no delay to
# ordinary turns. The other STT providers keep Pipecat's measured values.
STT_FINAL_TRANSCRIPT_WAIT_SECS = 1.0

# Sent as the key to an openai-compatible server when none is configured. The
# OpenAI client would otherwise fall back to OPENAI_API_KEY and send that key
# to a third-party server.
NO_API_KEY = "not-needed"


def _needs(value: str | None, provider: str, name: str) -> str:
    """Return a required setting, or fail naming the variable that should hold it."""
    if not value:
        raise ValueError(f"The {provider} provider needs {name}.")
    return value


# --- Speech-to-text ---------------------------------------------------------


def _build_gemini_stt(settings: Settings) -> STTService:
    # Streaming speech-to-text on the Gemini Live API.
    return GeminiSTTService(
        api_key=_needs(settings.google_api_key, "gemini", "GOOGLE_API_KEY"),
        ttfs_p99_latency=STT_FINAL_TRANSCRIPT_WAIT_SECS,
        settings=GeminiSTTService.Settings(
            model=settings.gemini_stt_model,
            languages=[Language.EN_US],
        ),
    )


def _build_deepgram_stt(settings: Settings) -> STTService:
    # Deepgram's streaming websocket API. Pipecat's measured final-transcript
    # wait for Deepgram (0.35 s) is kept.
    return DeepgramSTTService(
        api_key=_needs(settings.deepgram_api_key, "deepgram", "DEEPGRAM_API_KEY"),
        settings=DeepgramSTTService.Settings(
            model=settings.deepgram_stt_model,
            language=Language.EN,
        ),
    )


def _build_groq_stt(settings: Settings) -> STTService:
    # Whisper on Groq. Not streaming: each utterance is sent once the VAD in the
    # user aggregator says the caller stopped, so the transcript arrives later
    # than with a streaming STT (Pipecat's measured wait for Groq is 1.54 s).
    return GroqSTTService(
        api_key=_needs(settings.groq_api_key, "groq", "GROQ_API_KEY"),
        settings=GroqSTTService.Settings(
            model=settings.groq_stt_model,
            language=Language.EN,
        ),
    )


_STT_BUILDERS: dict[STTProvider, Callable[[Settings], STTService]] = {
    "gemini": _build_gemini_stt,
    "deepgram": _build_deepgram_stt,
    "groq": _build_groq_stt,
}


def build_stt(settings: Settings) -> STTService:
    """Build the speech-to-text service for ``settings.stt_provider``."""
    try:
        builder = _STT_BUILDERS[settings.stt_provider]
    except KeyError:
        raise ValueError(f"Unknown STT provider: {settings.stt_provider!r}") from None
    return builder(settings)


# --- Text-to-speech ---------------------------------------------------------


def _build_gemini_tts(settings: Settings) -> TTSService:
    # Gemini API backend (an API key), not Google Cloud Text-to-Speech.
    return GeminiTTSService(
        api_key=_needs(settings.google_api_key, "gemini", "GOOGLE_API_KEY"),
        settings=GeminiTTSService.Settings(
            model=settings.gemini_tts_model,
            voice=settings.gemini_tts_voice,
            language=Language.EN_US,
            prompt=TTS_STYLE,
        ),
    )


def _build_piper_tts(settings: Settings) -> TTSService:
    # Runs locally on the CPU, with no key or quota. Downloads the voice (about
    # 60 MB for a "medium" voice) on first use.
    return PiperTTSService(
        settings=PiperTTSService.Settings(
            voice=settings.piper_voice, length_scale=settings.piper_length_scale
        )
    )


def _build_cartesia_tts(settings: Settings) -> TTSService:
    # Cartesia's streaming websocket API: hosted, low latency, needs a key.
    return CartesiaTTSService(
        api_key=_needs(settings.cartesia_api_key, "cartesia", "CARTESIA_API_KEY"),
        settings=CartesiaTTSService.Settings(
            voice=_needs(settings.cartesia_voice, "cartesia", "CARTESIA_VOICE"),
            language=Language.EN,
        ),
    )


def _build_elevenlabs_tts(settings: Settings) -> TTSService:
    # ElevenLabs' streaming websocket API. The voice is an id from your library.
    return ElevenLabsTTSService(
        api_key=_needs(settings.elevenlabs_api_key, "elevenlabs", "ELEVENLABS_API_KEY"),
        settings=ElevenLabsTTSService.Settings(
            model=settings.elevenlabs_tts_model,
            voice=_needs(settings.elevenlabs_voice, "elevenlabs", "ELEVENLABS_VOICE"),
        ),
    )


def _build_openai_tts(settings: Settings) -> TTSService:
    # OpenAI's Realtime API, reading each sentence word for word. Pipecat 1.18
    # deprecates OpenAITTSService: OpenAI shuts down its Speech API models
    # (tts-1, gpt-4o-mini-tts) on 2027-01-06.
    return OpenAIRealtimeTTSService(
        api_key=_needs(settings.openai_api_key, "openai", "OPENAI_API_KEY"),
        settings=OpenAIRealtimeTTSService.Settings(
            model=settings.openai_tts_model,
            voice=settings.openai_tts_voice,
            instructions=TTS_STYLE,
        ),
    )


_TTS_BUILDERS: dict[TTSProvider, Callable[[Settings], TTSService]] = {
    "piper": _build_piper_tts,
    "cartesia": _build_cartesia_tts,
    "gemini": _build_gemini_tts,
    "elevenlabs": _build_elevenlabs_tts,
    "openai": _build_openai_tts,
}


def build_tts(settings: Settings) -> TTSService:
    """Build the text-to-speech service for ``settings.tts_provider``."""
    try:
        builder = _TTS_BUILDERS[settings.tts_provider]
    except KeyError:
        raise ValueError(f"Unknown TTS provider: {settings.tts_provider!r}") from None
    return builder(settings)


# --- LLM --------------------------------------------------------------------


def _build_gemini_llm(settings: Settings, system_prompt: str) -> LLMService:
    # A GoogleLLMService that retries a failed request on a fallback model,
    # asks the fallback first for a while after the main model fails, and if
    # every attempt fails says a short apology instead of going silent. See
    # receptionist/resilience.py for why Pipecat's own service needs this.
    # The other LLM providers don't have this layer yet.
    return ResilientGoogleLLMService(
        api_key=_needs(settings.google_api_key, "gemini", "GOOGLE_API_KEY"),
        fallback_model=settings.gemini_fallback_llm_model,
        cooldown_secs=settings.llm_cooldown_secs,
        stream_idle_timeout_secs=settings.llm_timeout_secs,
        settings=ResilientGoogleLLMService.Settings(
            model=settings.gemini_llm_model,
            system_instruction=system_prompt,
        ),
    )


def _build_groq_llm(settings: Settings, system_prompt: str) -> LLMService:
    llm = GroqLLMService(
        api_key=_needs(settings.groq_api_key, "groq", "GROQ_API_KEY"),
        settings=GroqLLMService.Settings(
            model=settings.groq_llm_model,
            system_instruction=system_prompt,
            # None sends no reasoning_effort, so Groq's default for the model applies.
            reasoning_effort=settings.groq_reasoning_effort,
        ),
    )
    # The call flow sends each step's instructions as a "developer" message.
    # GPT-OSS accepts that role; Qwen's chat template on Groq rejects the whole
    # request ("Unexpected message role"), so other models get "user" messages.
    llm.supports_developer_role = settings.groq_llm_model.startswith("openai/gpt-oss")
    return llm


def _build_openai_llm(settings: Settings, system_prompt: str) -> LLMService:
    return OpenAILLMService(
        api_key=_needs(settings.openai_api_key, "openai", "OPENAI_API_KEY"),
        settings=OpenAILLMService.Settings(
            model=settings.openai_llm_model,
            system_instruction=system_prompt,
        ),
    )


def _build_anthropic_llm(settings: Settings, system_prompt: str) -> LLMService:
    return AnthropicLLMService(
        api_key=_needs(settings.anthropic_api_key, "anthropic", "ANTHROPIC_API_KEY"),
        settings=AnthropicLLMService.Settings(
            model=settings.anthropic_llm_model,
            system_instruction=system_prompt,
        ),
    )


def _build_openai_compatible_llm(settings: Settings, system_prompt: str) -> LLMService:
    # Any server with an OpenAI-style chat completions API: OpenRouter,
    # Together, Fireworks, or a local Ollama or vLLM server.
    provider = "openai-compatible"
    llm = OpenAILLMService(
        api_key=settings.openai_compatible_api_key or NO_API_KEY,
        base_url=_needs(
            settings.openai_compatible_base_url, provider, "OPENAI_COMPATIBLE_BASE_URL"
        ),
        settings=OpenAILLMService.Settings(
            model=_needs(settings.openai_compatible_model, provider, "OPENAI_COMPATIBLE_MODEL"),
            system_instruction=system_prompt,
        ),
    )
    # Each step of the call flow sends its instructions as a "developer"
    # message. That role is OpenAI's own; many compatible servers don't know
    # it, so send those messages as "user" messages instead.
    llm.supports_developer_role = False
    return llm


_LLM_BUILDERS: dict[LLMProvider, Callable[[Settings, str], LLMService]] = {
    "gemini": _build_gemini_llm,
    "groq": _build_groq_llm,
    "openai": _build_openai_llm,
    "anthropic": _build_anthropic_llm,
    "openai-compatible": _build_openai_compatible_llm,
}


def build_llm(settings: Settings, system_prompt: str) -> LLMService:
    """Build the LLM for ``settings.llm_provider`` with the given system prompt."""
    try:
        builder = _LLM_BUILDERS[settings.llm_provider]
    except KeyError:
        raise ValueError(f"Unknown LLM provider: {settings.llm_provider!r}") from None
    return builder(settings, system_prompt)
