"""Builds the speech-to-text, LLM and text-to-speech services from settings.

Each part is chosen at runtime by ``STT_PROVIDER``, ``LLM_PROVIDER`` and
``TTS_PROVIDER``, so people can use the providers they already pay for. Adding
a provider means adding one builder to a table; nothing else in the bot changes.
"""

from __future__ import annotations

from collections.abc import Callable

from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.cartesia.tts import CartesiaTTSService, GenerationConfig
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.google.gemini_live.stt import GeminiSTTService
from pipecat.services.google.llm import GoogleLLMService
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

from receptionist.booking.speech import speak_phone_numbers
from receptionist.config import LLMProvider, Settings, STTProvider, TTSProvider
from receptionist.resilience import FallbackLLM
from receptionist.voice import FallbackTTS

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
    style = GenerationConfig(emotion=settings.cartesia_emotion, speed=settings.cartesia_speed)
    return CartesiaTTSService(
        api_key=_needs(settings.cartesia_api_key, "cartesia", "CARTESIA_API_KEY"),
        settings=CartesiaTTSService.Settings(
            voice=_needs(settings.cartesia_voice, "cartesia", "CARTESIA_VOICE"),
            language=Language.EN,
            generation_config=style if style.emotion or style.speed else None,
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


def build_tts(settings: Settings) -> TTSService | FallbackTTS:
    """Build the voice for ``settings.tts_provider``, with its backup if one is set.

    Every provider reads phone numbers in the LLM's text digit by digit
    (``speak_phone_numbers``), the way the bot's own read-backs are written.
    """

    def build(provider: str) -> TTSService:
        try:
            builder = _TTS_BUILDERS[provider]  # type: ignore[index]
        except KeyError:
            raise ValueError(f"Unknown TTS provider: {provider!r}") from None
        return builder(settings)

    tts: TTSService | FallbackTTS = build(settings.tts_provider)
    if settings.tts_fallback_provider:
        tts = FallbackTTS(tts, build(settings.tts_fallback_provider))
    tts.add_text_transformer(speak_phone_numbers)
    return tts


# --- LLM --------------------------------------------------------------------


def _build_gemini_llm(settings: Settings, system_prompt: str, model: str) -> LLMService:
    # No stream timeout of its own: FallbackLLM times out every provider's
    # attempts the same way (see receptionist/resilience.py).
    return GoogleLLMService(
        api_key=_needs(settings.google_api_key, "gemini", "GOOGLE_API_KEY"),
        stream_idle_timeout_secs=None,
        settings=GoogleLLMService.Settings(model=model, system_instruction=system_prompt),
    )


def _build_groq_llm(settings: Settings, system_prompt: str, model: str) -> LLMService:
    effort = (
        settings.groq_reasoning_effort
        if model == settings.groq_llm_model
        else settings.groq_fallback_reasoning_effort
    )
    llm = GroqLLMService(
        api_key=_needs(settings.groq_api_key, "groq", "GROQ_API_KEY"),
        settings=GroqLLMService.Settings(
            model=model,
            system_instruction=system_prompt,
            # None sends no reasoning_effort, so Groq's default for the model applies.
            reasoning_effort=effort,
        ),
    )
    # The call flow sends each step's instructions as a "developer" message.
    # GPT-OSS accepts that role; Qwen's chat template on Groq rejects the whole
    # request ("Unexpected message role"), so other models get "user" messages.
    llm.supports_developer_role = model.startswith("openai/gpt-oss")
    return llm


def _build_openai_llm(settings: Settings, system_prompt: str, model: str) -> LLMService:
    return OpenAILLMService(
        api_key=_needs(settings.openai_api_key, "openai", "OPENAI_API_KEY"),
        settings=OpenAILLMService.Settings(model=model, system_instruction=system_prompt),
    )


def _build_anthropic_llm(settings: Settings, system_prompt: str, model: str) -> LLMService:
    return AnthropicLLMService(
        api_key=_needs(settings.anthropic_api_key, "anthropic", "ANTHROPIC_API_KEY"),
        settings=AnthropicLLMService.Settings(model=model, system_instruction=system_prompt),
    )


def _build_openai_compatible_llm(settings: Settings, system_prompt: str, model: str) -> LLMService:
    # Any server with an OpenAI-style chat completions API: OpenRouter,
    # Together, Fireworks, or a local Ollama or vLLM server.
    provider = "openai-compatible"
    llm = OpenAILLMService(
        api_key=settings.openai_compatible_api_key or NO_API_KEY,
        base_url=_needs(
            settings.openai_compatible_base_url, provider, "OPENAI_COMPATIBLE_BASE_URL"
        ),
        settings=OpenAILLMService.Settings(
            model=_needs(model, provider, "OPENAI_COMPATIBLE_MODEL"),
            system_instruction=system_prompt,
        ),
    )
    # Each step of the call flow sends its instructions as a "developer"
    # message. That role is OpenAI's own; many compatible servers don't know
    # it, so send those messages as "user" messages instead.
    llm.supports_developer_role = False
    return llm


_LLM_BUILDERS: dict[LLMProvider, Callable[[Settings, str, str], LLMService]] = {
    "gemini": _build_gemini_llm,
    "groq": _build_groq_llm,
    "openai": _build_openai_llm,
    "anthropic": _build_anthropic_llm,
    "openai-compatible": _build_openai_compatible_llm,
}


def _fail_fast(llm: LLMService) -> None:
    """Stop the provider's SDK from retrying a failed request on its own.

    The OpenAI SDK (OpenAI, Groq, compatible servers) and Anthropic's retry a
    429 or a server error twice, waiting up to about 20 s in all, with nothing
    said to the caller. With another LLM to ask, asking it at once is better.
    Google's SDK doesn't retry unless told to.
    """
    if isinstance(llm, (OpenAILLMService, AnthropicLLMService)):
        llm._client = llm._client.with_options(max_retries=0)


def build_llm(settings: Settings, system_prompt: str) -> FallbackLLM:
    """Build the LLMs of ``settings.llm_chain``, asked in turn until one answers.

    With one LLM in the chain, it still gets the timeout, and the apology
    when it fails (see receptionist/resilience.py and receptionist/call.py).
    """
    llms = []
    for provider, model in settings.llm_chain:
        try:
            builder = _LLM_BUILDERS[provider]
        except KeyError:
            raise ValueError(f"Unknown LLM provider: {provider!r}") from None
        llms.append(builder(settings, system_prompt, model))
    # Every LLM with another after it fails fast; the last keeps its SDK's retries.
    for llm in llms[:-1]:
        _fail_fast(llm)
    return FallbackLLM(
        llms,
        timeout_secs=settings.llm_timeout_secs,
        cooldown_secs=settings.llm_cooldown_secs,
    )
