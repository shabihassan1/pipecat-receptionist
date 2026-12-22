"""Keeping the caller from hearing silence when the LLM fails.

``FallbackLLM`` puts one or more LLM services, from any providers, where the
LLM goes in the pipeline. The first is the main one; the others are asked, in
order, when the one before them fails. For example Gemini's main model, then
a lighter Gemini model, then Groq. It is Pipecat's ``LLMSwitcher`` with a
policy of its own, because Pipecat 1.19 has no failover that suits a call:

- ``ServiceSwitcherStrategyFailover`` only switches when an error leaves the
  service unusable for good (bad credentials, a malformed request). A 503
  "high demand", a 429 or a timeout counts as transient, so it stays on the
  failing service.
- ``LLMSwitcher(retry_on_failover=True)``, new in 1.19, does send the failed
  request to the next service, but only after such a switch, and it waits for
  the failed service to finish with no time limit. A stalled stream leaves the
  caller in silence until they speak again.
- The services report the failure only after streaming whatever text came
  before it. On the first live call the caller heard "I am" and then nothing.

So, for every request (one ``LLMContextFrame``):

1. Each service's reply is held back until a sentence is complete
   (``AttemptGuard``, an extension on each service). TTS waits for a full
   sentence anyway, so this costs no audible delay, and a failure never leaves
   half a sentence for TTS to speak. A failure before the first sentence has
   produced nothing the caller heard.
2. If the request fails before that point (a timeout, a connection error, a
   408, 429 or server error, or an error that leaves the service unusable),
   the same request goes to the next service, with the same context and
   tools. The caller hears only the answer that worked, with no apology.
   Every service is asked once per request, with one exception: a service
   whose 429 asked for a short wait is asked again if that wait is over by the
   time the others have failed. The attempts share a time budget of one
   timeout per service: the last one gets whatever is left, so a service that
   fails fast leaves the next more time.
3. A service that failed is put aside for a while (a cooldown), so the next
   requests ask the others first instead of paying for another failure. A 429
   (quota or rate limit) rests it for as long as the 429 says, or five minutes
   if it doesn't say or a daily quota ran out. A timeout or server error rests
   it for one minute, doubling while it keeps failing, up to five minutes. When
   the cooldown ends it is asked first again, and one good answer from it
   clears its record.
4. If every service fails, the error reaches the pipeline, and the call says
   a short fixed apology or hands over to a person (see ``call.py``).
5. A failure after the first sentence was released ends the reply after the
   last complete sentence: the caller has heard something whole, and starting
   the answer again elsewhere would be worse than stopping.

Remove this once Pipecat fails over on transient LLM errors and stalled
streams, and not only on errors that make a service unusable.
"""

from __future__ import annotations

import asyncio
import re
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import anthropic
import openai
from google.api_core.exceptions import DeadlineExceeded
from google.genai.errors import APIError
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtEndFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    LLMUpdateSettingsFrame,
    ManuallySwitchServiceFrame,
    SystemFrame,
)
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.service_switcher import ServiceSwitcherStrategyManual
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.base_llm_extension import BaseLLMExtension
from pipecat.services.llm_service import LLMService
from pipecat.utils.errors import ErrorCategory, extract_http_status_code
from pipecat.utils.string import match_endofsentence

# Said when no LLM could answer. Short, it takes the blame (the caller was
# clear; the bot failed), and it tells the caller what to do.
FALLBACK_APOLOGY = "Sorry, I'm having trouble on my end. Could you say that once more?"

# How long a service may go without producing anything, before its first
# words and between them, before the attempt counts as failed.
TIMEOUT_SECS = 5.0
# After a 429 from a service, how long to ask the others first, when it doesn't
# say how long to wait (``retry_after``). Also the longest rest after any 429.
QUOTA_COOLDOWN_SECS = 300.0
# After a timeout or server error from a service, how long to ask the others
# first. Doubles with each further failure in a row, up to the maximum.
COOLDOWN_SECS = 60.0
MAX_COOLDOWN_SECS = 300.0

# HTTP statuses worth another attempt: timeouts, rate limits and server errors.
_RETRYABLE_STATUSES = frozenset({408, 429})
_CONNECTION_ERRORS = (
    TimeoutError,
    DeadlineExceeded,
    ConnectionError,
    socket.gaierror,
    # The OpenAI SDK (OpenAI, Groq, compatible servers) and Anthropic's raise
    # their own, for timeouts too.
    openai.APIConnectionError,
    anthropic.APIConnectionError,
)
_RETRYABLE_CATEGORIES = frozenset(
    {
        ErrorCategory.CONNECTIVITY,
        ErrorCategory.SERVER,
        ErrorCategory.RATE_LIMIT,
        ErrorCategory.QUOTA,
    }
)
_QUOTA_CATEGORIES = frozenset({ErrorCategory.RATE_LIMIT, ErrorCategory.QUOTA})
# What an inference streams out. Anything else a service pushes (fixed
# speech it forwards, say) is not part of a reply.
_REPLY_FRAMES = (
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMThoughtStartFrame,
    LLMThoughtTextFrame,
    LLMThoughtEndFrame,
)


def _status(error: BaseException) -> int | None:
    if isinstance(error, APIError):
        return error.code
    return extract_http_status_code(error)


def is_retryable(error: BaseException | None, category: ErrorCategory | None = None) -> bool:
    """Whether a failed request might succeed if sent again, to another service or model."""
    if error is not None:
        if isinstance(error, _CONNECTION_ERRORS):
            return True
        status = _status(error)
        if status is not None:
            return status in _RETRYABLE_STATUSES or 500 <= status < 600
    return category in _RETRYABLE_CATEGORIES


def _is_quota_error(error: BaseException | None, category: ErrorCategory | None) -> bool:
    return (error is not None and _status(error) == 429) or category in _QUOTA_CATEGORIES


# How a 429 says when to come back: Groq's "Please try again in 1m13.9s", and
# Gemini's "Please retry in 25.02s" or "retryDelay": "15s". Gemini's can arrive
# as JSON inside a string, cut off before the retryDelay.
_TRY_AGAIN_IN = re.compile(r"(?:try again|retry) in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?")
_RETRY_DELAY = re.compile(r"retryDelay\W+([\d.]+)s")
_DAILY_QUOTA = re.compile(r"per ?day", re.IGNORECASE)


def retry_after(error: BaseException | None) -> float | None:
    """How many seconds a 429 asks to wait, or None if it doesn't say.

    A per-minute limit clears in seconds, so a provider that hit one is worth
    asking again soon. None for Gemini's daily limits: it suggests a short
    wait for those too, though they last until the next day.
    """
    if error is None:
        return None
    text = str(error)
    if _DAILY_QUOTA.search(text):
        return None
    if match := _TRY_AGAIN_IN.search(text):
        hours, minutes, amount, unit = match.groups()
        secs = float(amount or 0) / (1000 if unit == "ms" else 1)
        secs += int(hours or 0) * 3600 + int(minutes or 0) * 60
        return secs or None
    if match := _RETRY_DELAY.search(text):
        return float(match.group(1))
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after")) or None
    except (TypeError, ValueError):
        return None


def _short(error: BaseException | None) -> str:
    """A one-line description of an API error, without the full JSON body."""
    if error is None:
        return "no error recorded"
    if isinstance(error, APIError):
        return f"{error.code} {error.status}"
    status = _status(error)
    if status is not None:
        return f"{status} {type(error).__name__}"
    return f"{type(error).__name__}: {error}"


def model_name(llm: LLMService) -> str:
    """The model an LLM service asks, as configured."""
    return str(llm._settings.model)


def llm_services(llm: FrameProcessor) -> list[LLMService]:
    """The LLM services behind what sits where the LLM goes in the pipeline."""
    if isinstance(llm, LLMSwitcher):
        return list(llm.llms)
    return [llm]  # type: ignore[list-item]


@dataclass
class _AttemptTimeoutFrame(SystemFrame):
    """Queued to a service by its guard when the service's attempt stalls.

    A system frame, so the service handles it at once on its input task,
    apart from the inference it is there to stop.
    """

    context_frame: LLMContextFrame | None = None


@dataclass
class _Attempt:
    """One service answering one request."""

    context_frame: LLMContextFrame
    # How long the service may go without producing anything; None for ever.
    window: float | None
    last_activity: float
    # Frames held back until a sentence is complete.
    held: list[Frame] = field(default_factory=list)
    held_text: str = ""
    # Whether any of the reply has gone on to TTS. Past that point a failure
    # can't be answered by another service.
    released: bool = False
    # Whether the reply's end frame went on.
    ended: bool = False
    watchdog: asyncio.Task | None = None


class AttemptGuard(BaseLLMExtension):
    """Holds a service's reply until a sentence is complete, and reports its failures.

    One is attached to each service a ``FallbackLLM`` holds. Being an
    extension, it sees what any provider's service streams, the same way:
    the frames the service pushes, and the error it reports when a request
    fails. It times out an attempt that stalls, since most providers' services
    would wait for minutes.
    """

    # Closest to the service, so it sees the frames as the service pushed them.
    order = -10

    def __init__(self, fallback: FallbackLLM, **kwargs):
        super().__init__(**kwargs)
        self._fallback = fallback
        self._attempt: _Attempt | None = None
        # An attempt that failed or was interrupted, whose last frames may still
        # be on their way out of the service.
        self._dying: _Attempt | None = None

    @property
    def _service(self) -> LLMService:
        service = self.attached_service
        assert service is not None, "the guard is used before its service is set up"
        return service

    async def cleanup(self):
        await super().cleanup()
        for attempt in (self._attempt, self._dying):
            if attempt:
                await self._disarm(attempt)

    # --- What comes in -------------------------------------------------------

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, LLMContextFrame) and not frame.speculation:
            await self._begin(frame)
        elif isinstance(frame, _AttemptTimeoutFrame):
            await self._timed_out(frame.context_frame)
        elif isinstance(frame, InterruptionFrame) and self._attempt:
            # The caller talked over the reply: Pipecat stops the inference.
            await self._end(self._attempt)

    async def _begin(self, frame: LLMContextFrame) -> None:
        if self._attempt:
            await self._end(self._attempt)
        self._dying = None
        window = self._fallback.attempt_started(self._service, frame)
        attempt = _Attempt(frame, window, last_activity=_now())
        self._attempt = attempt
        if window:
            attempt.watchdog = self.create_task(self._watch(attempt), "llm_attempt_watchdog")

    async def _watch(self, attempt: _Attempt) -> None:
        assert attempt.window
        while (remaining := attempt.last_activity + attempt.window - _now()) > 0:
            await asyncio.sleep(remaining)
        attempt.watchdog = None
        await self.queue_frame(_AttemptTimeoutFrame(context_frame=attempt.context_frame))

    async def _timed_out(self, context_frame: LLMContextFrame | None) -> None:
        attempt = self._attempt
        if attempt is None or attempt.context_frame is not context_frame:
            return
        error = TimeoutError(f"no reply from the LLM for {attempt.window:.1f}s")
        taken_over = await self._fail(attempt, error, ErrorCategory.CONNECTIVITY)
        # Stop the stalled inference. Whatever it was still going to push is
        # dropped; nothing more comes once this returns.
        await self.cancel_inference_in_progress(context_frame)
        if attempt.released and not attempt.ended:
            attempt.ended = True
            await self.push_frame(LLMFullResponseEndFrame())
        if self._dying is attempt:
            self._dying = None
        if not taken_over:
            # Report it as the service's own error, so the call apologizes if
            # nothing was said. It passes the guard: the attempt is over.
            await self._service.push_error(error_msg=f"LLM timed out: {error}", exception=error)

    # --- What goes out -------------------------------------------------------

    async def filter_push_frame(self, frame: Frame, direction: FrameDirection) -> list[Frame]:
        if isinstance(frame, _AttemptTimeoutFrame):
            return []
        if direction == FrameDirection.UPSTREAM:
            if isinstance(frame, ErrorFrame):
                return await self._on_error(frame)
            return [frame]

        attempt = self._attempt
        if attempt is None:
            return self._after_attempt(frame)
        if isinstance(frame, SystemFrame):
            if isinstance(frame, FunctionCallsStartedFrame):
                # The model answered with a tool call. Tools take as long as
                # they take, and a request that ran one can't be sent again.
                await self._disarm(attempt)
                attempt.released = True
                return [*self._release(attempt), frame]
            return [frame]

        attempt.last_activity = _now()
        if isinstance(frame, LLMFullResponseEndFrame):
            attempt.ended = True
            await self._end(attempt)
            self._dying = None
            await self._fallback.attempt_succeeded(self._service, attempt.context_frame)
            return [*self._release(attempt), frame]
        if isinstance(frame, FunctionCallInProgressFrame):
            await self._disarm(attempt)
            attempt.released = True
            return [*self._release(attempt), frame]
        attempt.held.append(frame)
        if isinstance(frame, LLMTextFrame):
            attempt.held_text += frame.text
            if match_endofsentence(attempt.held_text):
                # A complete sentence: safe to let TTS speak it.
                return self._release(attempt)
        return []

    def _after_attempt(self, frame: Frame) -> list[Frame]:
        """A frame pushed with no attempt going: a dying attempt's last, or anything else."""
        dying = self._dying
        if dying is None:
            return [frame]
        if isinstance(frame, LLMFullResponseEndFrame):
            self._dying = None
            # The caller heard part of the reply, so it ends as usual; if they
            # heard none of it, its start never went out either.
            if dying.released and not dying.ended:
                dying.ended = True
                return [frame]
            return []
        if isinstance(frame, _REPLY_FRAMES):
            return []
        return [frame]

    def _release(self, attempt: _Attempt) -> list[Frame]:
        frames, attempt.held, attempt.held_text = attempt.held, [], ""
        if frames:
            attempt.released = True
        return frames

    async def _on_error(self, frame: ErrorFrame) -> list[Frame]:
        attempt = self._attempt
        if (
            attempt is None
            or frame.fatal
            or frame.processor is not self._service
            or frame.category is ErrorCategory.APPLICATION
            or not (is_retryable(frame.exception, frame.category) or not self._service.is_usable)
        ):
            # Not a failed request of this service's: a tool's error, say.
            return [frame]
        taken_over = await self._fail(attempt, frame.exception, frame.category)
        # Another service is answering, so the error goes no further.
        return [] if taken_over else [frame]

    async def _fail(
        self, attempt: _Attempt, error: BaseException | None, category: ErrorCategory | None
    ) -> bool:
        """End a failed attempt. Returns whether another service took the request over."""
        await self._end(attempt)
        # The unfinished sentence is never spoken.
        attempt.held, attempt.held_text = [], ""
        return await self._fallback.attempt_failed(
            self._service, attempt.context_frame, error, category, released=attempt.released
        )

    async def _end(self, attempt: _Attempt) -> None:
        await self._disarm(attempt)
        if self._attempt is attempt:
            self._attempt = None
            if not attempt.ended:
                self._dying = attempt

    async def _disarm(self, attempt: _Attempt) -> None:
        task, attempt.watchdog = attempt.watchdog, None
        if task and task is not asyncio.current_task():
            await self.cancel_task(task)


def _now() -> float:
    return asyncio.get_running_loop().time()


@dataclass
class _Request:
    """One request, as the services have been asked it."""

    # The frame that asked it, and the copies sent to the other services.
    frame_ids: set[int]
    # The services to ask, in order.
    order: list[LLMService]
    asked: list[LLMService] = field(default_factory=list)
    # Those whose 429 said when to come back. Each gets one second chance.
    come_back: list[LLMService] = field(default_factory=list)
    deadline: float | None = None


class FallbackLLM(LLMSwitcher):
    """LLM services from any providers, asked in turn until one answers.

    See the module docstring for why this exists and how it behaves. It goes
    where an LLM goes in the pipeline, and Pipecat Flows takes it as its LLM.
    """

    def __init__(
        self,
        llms: Sequence[LLMService],
        *,
        timeout_secs: float | None = TIMEOUT_SECS,
        cooldown_secs: float = COOLDOWN_SECS,
        quota_cooldown_secs: float = QUOTA_COOLDOWN_SECS,
        max_cooldown_secs: float = MAX_COOLDOWN_SECS,
    ):
        """Initialize the fallback chain.

        Args:
            llms: The services to ask, the main one first. Each is asked once
                per request, or twice if its 429 asked for a short wait.
            timeout_secs: How long a service may go without producing
                anything before its attempt fails. ``None`` waits for ever.
            cooldown_secs: After a timeout or server error from a service, how
                long to ask the others first. Doubles with each further failure
                in a row. 0 always asks in the configured order.
            quota_cooldown_secs: After a 429 from a service, how long to ask
                the others first, unless the 429 asks for a shorter wait.
            max_cooldown_secs: The most that ``cooldown_secs`` doubles up to.
        """
        if not llms:
            raise ValueError("FallbackLLM needs at least one LLM service")
        super().__init__(list(llms), strategy_type=ServiceSwitcherStrategyManual)
        for llm in llms:
            llm.add_extension(AttemptGuard(self))
        self._timeout_secs = timeout_secs or None
        self._cooldown_secs = cooldown_secs
        self._quota_cooldown_secs = quota_cooldown_secs
        self._max_cooldown_secs = max(max_cooldown_secs, cooldown_secs)
        # The clock for cooldowns and the time budget; tests replace it.
        self._clock = time.monotonic
        self._resting_until = [0.0] * len(llms)
        # Failures of each service since it last answered.
        self._failures = [0] * len(llms)
        self._request: _Request | None = None
        # The service that gave the last reply, or None if none did.
        self.last_reply_llm: LLMService | None = None

    @property
    def last_reply_model(self) -> str | None:
        """The model that gave the last reply, or None if none did."""
        return model_name(self.last_reply_llm) if self.last_reply_llm else None

    def attempt_order(self) -> list[LLMService]:
        """The services to ask for the next request, in order: the rested ones first."""
        now = self._clock()
        usable = [llm for llm in self.llms if llm.is_usable] or list(self.llms)
        ready = [llm for llm in usable if self._resting_until[self._index(llm)] <= now]
        return ready + [llm for llm in usable if llm not in ready]

    def _index(self, llm: LLMService) -> int:
        return next(i for i, member in enumerate(self.llms) if member is llm)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, LLMContextFrame) and not frame.speculation:
            await self._start_request(frame)
        elif (
            isinstance(frame, LLMUpdateSettingsFrame)
            and frame.service is None
            and frame.delta is not None
            and set(frame.delta.given_fields()) <= {"system_instruction"}
        ):
            # Pipecat Flows sets each step's system instruction this way. Every
            # service needs it, not only the one asked now.
            frame.reach_inactive_services = True
        await super().process_frame(frame, direction)

    async def _switch_to(self, llm: LLMService) -> None:
        if llm is not self.active_llm:
            await self.strategy.handle_frame(
                ManuallySwitchServiceFrame(service=llm), FrameDirection.DOWNSTREAM
            )

    async def _start_request(self, frame: LLMContextFrame) -> None:
        order = self.attempt_order()
        self.last_reply_llm = None
        budget = self._timeout_secs * len(order) if self._timeout_secs else None
        self._request = _Request(
            frame_ids={frame.id},
            order=order,
            deadline=self._clock() + budget if budget else None,
        )
        await self._switch_to(order[0])

    def attempt_started(self, llm: LLMService, frame: LLMContextFrame) -> float | None:
        """Note that a service started on a request. Returns how long it may stall."""
        request = self._request
        if not self._timeout_secs or request is None or frame.id not in request.frame_ids:
            return self._timeout_secs
        request.asked.append(llm)
        if self._next_llm(request) is None and request.deadline is not None:
            if self._second_chance(request, within=self._timeout_secs):
                # A rate-limited service will be free by then: leave it time.
                return self._timeout_secs
            # The last chance before the apology gets the rest of the budget.
            return max(self._timeout_secs, request.deadline - self._clock())
        return self._timeout_secs

    def _next_llm(self, request: _Request) -> LLMService | None:
        return next(
            (llm for llm in request.order if llm not in request.asked and llm.is_usable), None
        )

    def _second_chance(self, request: _Request, *, within: float = 0.0) -> LLMService | None:
        """A service whose 429 asked for a wait that is over, or will be ``within`` seconds.

        Live, Groq asked for 2.4 s, both Gemini models then took 6 s to fail,
        and the call was handed over while Groq was free again.
        """
        at = self._clock() + within
        if request.deadline is not None and at >= request.deadline:
            return None
        return next(
            (
                llm
                for llm in request.come_back
                if llm.is_usable and self._resting_until[self._index(llm)] <= at
            ),
            None,
        )

    async def attempt_failed(
        self,
        llm: LLMService,
        frame: LLMContextFrame,
        error: BaseException | None,
        category: ErrorCategory | None,
        *,
        released: bool,
    ) -> bool:
        """A service's request failed. Returns whether another service took it over."""
        self._rest(llm, error, category)
        if released:
            logger.warning(
                f"{self}: {model_name(llm)} failed after the first sentence was spoken; "
                f"ending the reply there: {_short(error)}"
            )
            return False
        request = self._request
        if request is None or frame.id not in request.frame_ids:
            # A newer request has started since; this one needs no answer.
            return True
        following = self._next_llm(request)
        if following is None and (following := self._second_chance(request)):
            request.come_back.remove(following)
        elif request.asked.count(llm) == 1 and retry_after(error) is not None:
            request.come_back.append(llm)
        if following is None:
            logger.error(
                f"{self}: {model_name(llm)} failed too ({_short(error)}); no LLM left to ask"
            )
            return False
        logger.warning(
            f"{self}: {model_name(llm)} failed before anything was spoken ({_short(error)}); "
            f"asking {model_name(following)}"
        )
        retry = replace(frame)
        request.frame_ids.add(retry.id)
        await self._switch_to(following)
        await following.queue_frame(retry)
        return True

    async def attempt_succeeded(self, llm: LLMService, frame: LLMContextFrame) -> None:
        """A service answered a request."""
        i = self._index(llm)
        if self._failures[i] or self._resting_until[i]:
            logger.info(f"{self}: {model_name(llm)} answered again")
        self._failures[i] = 0
        self._resting_until[i] = 0.0
        request = self._request
        if request is not None and frame.id in request.frame_ids:
            self.last_reply_llm = llm
            if llm is not self.llms[0]:
                # Pipecat labels each metric with the service that made it.
                logger.info(f"{self}: this reply came from {model_name(llm)}")

    def _rest(
        self, llm: LLMService, error: BaseException | None, category: ErrorCategory | None
    ) -> None:
        """Ask the other services first for a while, after this one failed."""
        i = self._index(llm)
        self._failures[i] += 1
        if len(self.llms) < 2:
            return
        if _is_quota_error(error, category):
            # A second more than asked, so the limit has cleared by then.
            asked = retry_after(error)
            secs = self._quota_cooldown_secs
            if asked is not None:
                secs = min(asked + 1, secs)
        else:
            doublings = self._failures[i] - 1
            secs = min(self._cooldown_secs * 2**doublings, self._max_cooldown_secs)
        if secs <= 0:
            return
        self._resting_until[i] = max(self._resting_until[i], self._clock() + secs)
        logger.warning(
            f"{self}: asking the other LLMs first for the next {secs:.0f}s "
            f"({model_name(llm)} failed {self._failures[i]}x in a row)"
        )
