"""Keeping the caller from hearing silence when the LLM fails.

WORKAROUND for Pipecat 1.18. ``GoogleLLMService._process_context`` catches any
API error, including a 503 UNAVAILABLE ("high demand") raised in the middle of
a streamed response, pushes it as a non-fatal ``ErrorFrame`` and ends the
response. Nothing retries it:

- ``retry_on_timeout`` only re-issues a request whose first chunk never
  arrives. It does not cover errors, or anything after the first chunk.
- ``ServiceSwitcher`` with ``ServiceSwitcherStrategyFailover`` only fails over
  when the error makes the service unusable (a permanent category such as
  authentication). A 503 is classified as a transient server error, so the
  switcher keeps the same service, and in any case it never replays the
  request that failed.

So the caller hears whatever text had streamed before the error (on the first
live call: "I am") and then nothing. ``ResilientGoogleLLMService`` handles that
here, in the bot, without changing Pipecat:

1. Streamed text is held back until a sentence is complete. TTS waits for a
   full sentence before speaking anyway, so this costs no audible delay, and a
   failure never leaves half a sentence for TTS to speak. A failure before the
   first sentence has produced nothing the caller heard.
2. If the request fails before that point (an error or a stall past the
   timeout), it is sent once more to a fallback model. The attempts share a
   time budget of twice the per-attempt timeout: the last one gets whatever is
   left, so a main model that fails fast leaves the fallback more time rather
   than ending in an early apology.
3. A failed main model is put aside for a while (a cooldown), so the next
   turns ask the fallback first instead of paying for another stall. Free-tier
   Gemini can stall on almost every request for minutes at a time, and each
   stall costs the caller the full timeout in silence. A 429 (quota or rate
   limit) rests the main model for five minutes, since quotas don't refill in
   seconds. A timeout or server error rests it for one minute, doubling while
   it keeps failing, up to five minutes. When the cooldown ends, the main
   model is asked first again, and one good answer from it clears the record.
4. If every attempt fails, the bot says a short fixed apology that takes the
   blame, so the caller knows to repeat themselves. ``before_apology`` is
   asked first: when the bot has failed the caller once too often, the call
   is handed to a person instead, and their "please hold" replaces it.
5. A failure after the first sentence was released ends the reply after the
   last complete sentence: the caller has heard something whole, and starting
   the answer again would be worse than stopping.

Remove this once Pipecat retries transient LLM errors itself.
"""

from __future__ import annotations

import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from google.api_core.exceptions import DeadlineExceeded
from google.genai.errors import APIError, ClientError, ServerError
from google.genai.types import Candidate, Content, GenerateContentResponse, Part
from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService
from pipecat.utils.string import match_endofsentence

# Said when no model could answer. Short, it takes the blame (the caller was
# clear; the bot failed), and it tells the caller what to do.
FALLBACK_APOLOGY = "Sorry, I'm having trouble on my end. Could you say that once more?"

# HTTP statuses worth another attempt: timeouts, rate limits and server errors.
_RETRYABLE_CLIENT_CODES = frozenset({408, 429})

# After a 429 on the main model, how long to send requests to the fallback first.
QUOTA_COOLDOWN_SECS = 300.0
# After a timeout or server error on the main model, how long to send requests
# to the fallback first. Doubles with each further failure, up to the maximum.
COOLDOWN_SECS = 60.0
MAX_COOLDOWN_SECS = 300.0


def is_retryable(error: BaseException) -> bool:
    """Whether a failed request might succeed if sent again, possibly to another model."""
    if isinstance(error, ServerError):
        return True
    if isinstance(error, ClientError):
        return error.code in _RETRYABLE_CLIENT_CODES
    if isinstance(error, APIError):
        return False
    return isinstance(error, (TimeoutError, DeadlineExceeded, ConnectionError, socket.gaierror))


def _is_quota_error(error: BaseException) -> bool:
    return isinstance(error, ClientError) and error.code == 429


def _short(error: BaseException) -> str:
    """A one-line description of an API error, without the full JSON body."""
    if isinstance(error, APIError):
        return f"{error.code} {error.status}"
    return f"{type(error).__name__}: {error}"


def _spoken_text(chunk: GenerateContentResponse) -> str:
    """The answer text in a streamed chunk, leaving out thoughts."""
    text = ""
    for candidate in chunk.candidates or []:
        if candidate.content and candidate.content.parts:
            for part in candidate.content.parts:
                if part.text and not part.thought:
                    text += part.text
    return text


def _text_chunk(text: str) -> GenerateContentResponse:
    """A chunk carrying fixed text, shaped like one the API streams."""
    return GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text=text)]))]
    )


class ResilientGoogleLLMService(GoogleLLMService):
    """``GoogleLLMService`` that retries a failed request and never ends in silence.

    See the module docstring for why this exists and how it behaves.
    """

    def __init__(
        self,
        *,
        fallback_model: str | None = None,
        apology: str = FALLBACK_APOLOGY,
        quota_cooldown_secs: float = QUOTA_COOLDOWN_SECS,
        cooldown_secs: float = COOLDOWN_SECS,
        max_cooldown_secs: float = MAX_COOLDOWN_SECS,
        **kwargs,
    ):
        """Initialize the service.

        Args:
            fallback_model: Model for the second attempt when the first fails.
                ``None`` retries the main model once instead.
            apology: What to say when every attempt fails.
            quota_cooldown_secs: After a 429 from the main model, how long to try
                the fallback model first.
            cooldown_secs: After a timeout or server error from the main model,
                how long to try the fallback model first. Doubles with each
                further failure in a row. 0 always tries the main model first.
            max_cooldown_secs: The most that ``cooldown_secs`` doubles up to.
            **kwargs: Passed to ``GoogleLLMService``.
        """
        super().__init__(**kwargs)
        self._fallback_model = fallback_model
        self._apology = apology
        self._quota_cooldown_secs = quota_cooldown_secs
        self._cooldown_secs = cooldown_secs
        self._max_cooldown_secs = max(max_cooldown_secs, cooldown_secs)
        # The clock for cooldowns and the time budget; tests replace it.
        self._clock = time.monotonic
        self._main_model_resting_until = 0.0
        # Failures of the main model since it last answered.
        self._main_model_failures = 0
        # Which model produced the last reply, or None if none did.
        self.last_reply_model: str | None = None
        # The per-attempt wait for the first chunk, as configured.
        self._attempt_timeout_secs = self._stream_idle_timeout_secs
        # Called when every attempt failed, before the apology. Returns whether
        # to say it; see the module docstring.
        self.before_apology: Callable[[], Awaitable[bool]] | None = None

    def attempt_models(self) -> list[str]:
        """The models to try for the next request, in order."""
        main = str(self._settings.model)
        fallback = self._fallback_model or main
        if fallback != main and self._clock() < self._main_model_resting_until:
            return [fallback, main]
        return [main, fallback]

    def _rest_main_model(self, main: str, error: BaseException) -> None:
        """Ask the fallback first for a while, after the main model failed."""
        self._main_model_failures += 1
        if not self._fallback_model or self._fallback_model == main:
            return
        if _is_quota_error(error):
            secs = self._quota_cooldown_secs
        else:
            doublings = self._main_model_failures - 1
            secs = min(self._cooldown_secs * 2**doublings, self._max_cooldown_secs)
        if secs <= 0:
            return
        self._main_model_resting_until = max(self._main_model_resting_until, self._clock() + secs)
        logger.warning(
            f"{self}: asking {self._fallback_model} first for the next {secs:.0f}s "
            f"({main} failed {self._main_model_failures}x in a row)"
        )

    def _main_model_answered(self, main: str) -> None:
        if self._main_model_failures or self._main_model_resting_until:
            logger.info(f"{self}: {main} answered again; asking it first")
        self._main_model_failures = 0
        self._main_model_resting_until = 0.0

    async def _stream_response(self, context: LLMContext) -> AsyncIterator[GenerateContentResponse]:
        models = self.attempt_models()
        main = str(self._settings.model)
        self.last_reply_model = None
        last_error: BaseException | None = None
        timeout = self._attempt_timeout_secs
        deadline = self._clock() + 2 * timeout if timeout else None
        for attempt, model in enumerate(models, start=1):
            # The parent reads the model from settings when it builds the request
            # and when it labels metrics, so point it at this attempt's model.
            self._settings.model = model
            if deadline and attempt == len(models):
                # The last chance before the apology gets the rest of the budget.
                self._stream_idle_timeout_secs = max(timeout, deadline - self._clock())
            held: list[GenerateContentResponse] = []
            held_text = ""
            released = False
            try:
                async for chunk in super()._stream_response(context):
                    held.append(chunk)
                    held_text += _spoken_text(chunk)
                    if match_endofsentence(held_text):
                        # A complete sentence: safe to let TTS speak it.
                        for held_chunk in held:
                            yield held_chunk
                        held.clear()
                        held_text = ""
                        released = True
                # The stream ended normally: release whatever is left.
                for held_chunk in held:
                    yield held_chunk
                self.last_reply_model = model
                if model == main:
                    self._main_model_answered(main)
                else:
                    # Pipecat labels the TTFB metric with the main model.
                    logger.info(f"{self}: this reply came from {model}")
                return
            except Exception as e:
                if not is_retryable(e):
                    raise
                last_error = e
                if model == main:
                    self._rest_main_model(main, e)
                if released:
                    self.last_reply_model = model
                    logger.warning(
                        f"{self}: {model} failed after the first sentence was spoken; "
                        f"ending the reply there: {_short(e)}"
                    )
                    await self.push_error(
                        error_msg=f"LLM failed mid-reply, reply cut short: {_short(e)}",
                        exception=e,
                    )
                    return
                if attempt < len(models):
                    logger.warning(
                        f"{self}: {model} failed before anything was spoken ({_short(e)}); "
                        f"retrying with {models[attempt]}"
                    )
                else:
                    logger.error(f"{self}: {model} failed too ({_short(e)}); saying the apology")
            finally:
                # Put the main model back unless a settings update changed it meanwhile.
                if self._settings.model == model:
                    self._settings.model = main
                self._stream_idle_timeout_secs = timeout

        # Every attempt failed before the caller heard anything.
        await self.push_error(
            error_msg=(
                "LLM failed on every attempt, said the fallback apology: "
                f"{_short(last_error) if last_error else 'no error recorded'}"
            ),
            exception=last_error,
        )
        if self.before_apology is None or await self.before_apology():
            yield _text_chunk(self._apology)
