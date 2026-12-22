"""The LLM recovers from failed requests instead of leaving the caller in silence.

``FallbackLLM`` runs in a real pipeline here, in front of a sink that records
what would reach TTS. The Gemini API is replaced by scripted streams, so these
tests need no key or network. Whole calls are in ``test_fallback_calls.py``.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from google.genai.errors import ClientError, ServerError
from google.genai.types import Candidate, Content, GenerateContentResponse, Part
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.google.llm import GoogleLLMService
from pipecat.workers.runner import WorkerRunner
from scripted_llm import gemini

from receptionist.resilience import (
    COOLDOWN_SECS,
    FALLBACK_APOLOGY,
    MAX_COOLDOWN_SECS,
    QUOTA_COOLDOWN_SECS,
    FallbackLLM,
    is_retryable,
    model_name,
    retry_after,
)

MAIN, FALLBACK = "main-model", "fallback-model"


def server_error() -> ServerError:
    return ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})


def quota_error() -> ClientError:
    return ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})


def bad_request() -> ClientError:
    return ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}})


class Stall:
    """A pause in the stream: the model says nothing for ``secs``."""

    def __init__(self, secs: float) -> None:
        self.secs = secs


def _text_chunk(text: str) -> GenerateContentResponse:
    return GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[Part(text=text)]))]
    )


async def _play(script):
    for item in script:
        if isinstance(item, Stall):
            await asyncio.sleep(item.secs)
        elif isinstance(item, BaseException):
            raise item
        elif callable(item):
            item()
        else:
            yield _text_chunk(item)


class ScriptedAPI:
    """Stands in for Gemini's streamed response: one script per request, in order.

    A script is a list of text pieces; an exception is raised at that point of
    the stream instead, and a ``Stall`` waits.
    """

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.models: list[str] = []

    def install(self, monkeypatch):
        api = self

        async def fake_stream_response(service, context):
            api.models.append(model_name(service))
            async for chunk in _play(api.scripts.pop(0)):
                yield chunk

        monkeypatch.setattr(GoogleLLMService, "_stream_response", fake_stream_response)
        return self


class ModelAPI:
    """Stands in for the API with one fixed behavior per model, for any number of requests."""

    def __init__(self, **scripts_by_model):
        self.scripts = {name.replace("_", "-"): script for name, script in scripts_by_model.items()}
        self.models: list[str] = []

    def install(self, monkeypatch):
        api = self

        async def fake_stream_response(service, context):
            model = model_name(service)
            api.models.append(model)
            async for chunk in _play(api.scripts[model]):
                yield chunk

        monkeypatch.setattr(GoogleLLMService, "_stream_response", fake_stream_response)
        return self


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Sink(FrameProcessor):
    """What leaves the LLM on its way to TTS."""

    def __init__(self) -> None:
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            self.frames.append(frame)
        await self.push_frame(frame, direction)

    def count(self, kind: type) -> int:
        return sum(isinstance(f, kind) for f in self.frames)


class Reply:
    def __init__(self, frames: list[Frame], errors: list[ErrorFrame]) -> None:
        self.frames = frames
        self.errors = errors
        self.text = "".join(f.text for f in frames if isinstance(f, LLMTextFrame))
        self.starts = sum(isinstance(f, LLMFullResponseStartFrame) for f in frames)
        self.ends = sum(isinstance(f, LLMFullResponseEndFrame) for f in frames)


class Harness:
    """A ``FallbackLLM`` in a running pipeline. Use ``async with``."""

    def __init__(self, llm: FallbackLLM) -> None:
        self.llm = llm
        self.sink = Sink()
        self.errors: list[ErrorFrame] = []
        self.worker = PipelineWorker(
            Pipeline([llm, self.sink]), params=PipelineParams(), enable_rtvi=False
        )

        @self.worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker, frame: ErrorFrame):
            self.errors.append(frame)

        self._runner = WorkerRunner(handle_sigint=False)
        self._run: asyncio.Task | None = None

    async def __aenter__(self) -> Harness:
        await self._runner.add_workers(self.worker)
        self._run = asyncio.create_task(self._runner.run())
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._runner.cancel()
        if self._run:
            await asyncio.wait_for(self._run, timeout=5)

    async def ask(self, timeout: float = 5.0) -> Reply:
        """One request: wait until its reply ends, or the error says no LLM could answer."""
        frames_before, errors_before = len(self.sink.frames), len(self.errors)
        context = LLMContext(messages=[{"role": "user", "content": "When do you open?"}])
        await self.worker.queue_frame(LLMContextFrame(context=context))
        deadline = time.monotonic() + timeout
        while (
            self.sink.count(LLMFullResponseEndFrame)
            == sum(isinstance(f, LLMFullResponseEndFrame) for f in self.sink.frames[:frames_before])
            and len(self.errors) == errors_before
        ):
            if time.monotonic() > deadline:
                raise AssertionError(f"no reply; frames: {self.sink.frames[frames_before:]}")
            await asyncio.sleep(0.01)
        # Let a cut-short reply's error, or a reply after an error, arrive too.
        await asyncio.sleep(0.05)
        return Reply(self.sink.frames[frames_before:], self.errors[errors_before:])


def make_llm(*models: str, timeout_secs: float = 5.0, **kwargs) -> FallbackLLM:
    llm = FallbackLLM(
        [gemini(m) for m in models or (MAIN, FALLBACK)], timeout_secs=timeout_secs, **kwargs
    )
    llm._clock = FakeClock()
    return llm


async def ask_once(llm: FallbackLLM) -> Reply:
    async with Harness(llm) as h:
        return await h.ask()


async def ask_turns(llm: FallbackLLM, turns: int, between=None) -> list[Reply]:
    replies = []
    async with Harness(llm) as h:
        for _ in range(turns):
            replies.append(await h.ask())
            if between:
                between()
    return replies


def resting_for(llm: FallbackLLM, model: str) -> float:
    i = next(i for i, m in enumerate(llm.llms) if model_name(m) == model)
    return llm._resting_until[i] - llm._clock.now


# --- One request ----------------------------------------------------------------


async def test_a_good_stream_passes_through(monkeypatch):
    api = ScriptedAPI(["We open ", "at seven. ", "See you then."]).install(monkeypatch)

    reply = await ask_once(make_llm())

    assert reply.text == "We open at seven. See you then."
    assert (reply.starts, reply.ends) == (1, 1)
    assert api.models == [MAIN]
    assert reply.errors == []


async def test_503_before_any_text_goes_to_the_fallback_with_no_error(monkeypatch):
    api = ScriptedAPI([server_error()], ["We open at seven."]).install(monkeypatch)
    llm = make_llm()

    reply = await ask_once(llm)

    assert reply.text == "We open at seven."
    assert api.models == [MAIN, FALLBACK]
    # One whole reply, as if the fallback had been asked first; no apology.
    assert (reply.starts, reply.ends) == (1, 1)
    assert reply.errors == []
    assert llm.last_reply_model == FALLBACK


async def test_503_mid_stream_drops_the_partial_text_and_retries(monkeypatch):
    # What the first live call hit: two tokens, then 503. The caller must not
    # hear "I am" followed by a different answer.
    api = ScriptedAPI(["I ", "am", server_error()], ["We open at seven."]).install(monkeypatch)

    reply = await ask_once(make_llm())

    assert reply.text == "We open at seven."
    assert api.models == [MAIN, FALLBACK]


async def test_a_timeout_error_is_retried(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["Hello."]).install(monkeypatch)

    reply = await ask_once(make_llm())

    assert reply.text == "Hello."
    assert api.models == [MAIN, FALLBACK]


async def test_a_stalled_request_times_out_and_goes_to_the_fallback(monkeypatch):
    api = ScriptedAPI([Stall(5), "Too late."], ["Hello."]).install(monkeypatch)
    started = time.monotonic()

    reply = await ask_once(make_llm(timeout_secs=0.3))

    assert reply.text == "Hello."
    assert api.models == [MAIN, FALLBACK]
    assert reply.errors == []
    assert time.monotonic() - started < 2


async def test_a_stall_between_words_counts_too(monkeypatch):
    api = ScriptedAPI(["We open", Stall(5), " at nine."], ["We open at seven."]).install(
        monkeypatch
    )

    reply = await ask_once(make_llm(timeout_secs=0.3))

    assert reply.text == "We open at seven."
    assert api.models == [MAIN, FALLBACK]


async def test_when_every_attempt_fails_the_error_reaches_the_pipeline(monkeypatch):
    # The call turns it into the apology or a hand-over (test_real_call.py).
    api = ScriptedAPI([server_error()], [server_error()]).install(monkeypatch)
    llm = make_llm()

    reply = await ask_once(llm)

    assert reply.text == ""
    assert reply.starts == 0
    assert llm.last_reply_model is None
    assert api.models == [MAIN, FALLBACK]
    assert len(reply.errors) == 1
    assert reply.errors[0].processor is llm.llms[1]


async def test_when_every_attempt_stalls_the_timeout_reaches_the_pipeline(monkeypatch):
    ModelAPI(main_model=[Stall(5)], fallback_model=[Stall(5)]).install(monkeypatch)
    llm = make_llm(timeout_secs=0.2)

    reply = await ask_once(llm)

    assert reply.text == ""
    assert [type(e.exception) for e in reply.errors] == [TimeoutError]


async def test_failure_after_a_spoken_sentence_ends_the_reply(monkeypatch):
    api = ScriptedAPI(["We open at seven. ", "On Sat", server_error()]).install(monkeypatch)

    reply = await ask_once(make_llm())

    # The sentence already released stays; the broken one is never sent to TTS.
    assert reply.text == "We open at seven. "
    assert (reply.starts, reply.ends) == (1, 1)
    assert api.models == [MAIN]
    assert len(reply.errors) == 1


async def test_a_stall_after_a_spoken_sentence_ends_the_reply(monkeypatch):
    api = ScriptedAPI(["We open at seven. ", "On Sat", Stall(5)]).install(monkeypatch)

    reply = await ask_once(make_llm(timeout_secs=0.3))

    assert reply.text == "We open at seven. "
    assert (reply.starts, reply.ends) == (1, 1)
    assert api.models == [MAIN]


async def test_an_error_that_isnt_the_providers_is_not_retried(monkeypatch):
    api = ScriptedAPI([ValueError("bug")]).install(monkeypatch)
    llm = make_llm()

    reply = await ask_once(llm)

    assert api.models == [MAIN]
    assert len(reply.errors) == 1
    assert llm.llms[0].is_usable


async def test_a_bad_request_is_not_retried(monkeypatch):
    # It would fail the same way anywhere. (Whether an error writes a service
    # off for good is Pipecat's call; see test_fallback_calls.py.)
    api = ScriptedAPI([bad_request()]).install(monkeypatch)

    reply = await ask_once(make_llm())

    assert api.models == [MAIN]
    assert len(reply.errors) == 1


async def test_a_fast_failure_leaves_the_fallback_the_rest_of_the_budget(monkeypatch):
    # The budget is one timeout per LLM. The 429 came back at once, so the
    # fallback may take nearly two timeouts.
    ScriptedAPI([quota_error()], [Stall(0.6), "Hello."]).install(monkeypatch)

    reply = await ask_once(make_llm(timeout_secs=0.4))

    assert reply.text == "Hello."


async def test_a_slow_failure_leaves_the_fallback_its_own_timeout(monkeypatch):
    ScriptedAPI([Stall(5)], [Stall(0.6), "Hello."]).install(monkeypatch)
    llm = make_llm(timeout_secs=0.4)
    llm._clock = time.monotonic  # the budget runs out in real time here

    reply = await ask_once(llm)

    assert reply.text == ""
    assert len(reply.errors) == 1


async def test_a_third_llm_is_asked_when_two_fail(monkeypatch):
    api = ScriptedAPI([server_error()], [quota_error()], ["Hello."]).install(monkeypatch)

    reply = await ask_once(make_llm(MAIN, FALLBACK, "third-model"))

    assert reply.text == "Hello."
    assert api.models == [MAIN, FALLBACK, "third-model"]
    assert reply.errors == []


async def test_alone_an_llm_is_asked_once(monkeypatch):
    api = ScriptedAPI([server_error()]).install(monkeypatch)

    reply = await ask_once(make_llm(MAIN))

    assert api.models == [MAIN]
    assert len(reply.errors) == 1


@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        (server_error(), True),
        (quota_error(), True),
        (TimeoutError(), True),
        (ConnectionError(), True),
        (bad_request(), False),
        (ClientError(401, {"error": {"code": 401}}), False),
        (ValueError("bug"), False),
    ],
)
def test_which_errors_are_retried(error, retryable):
    assert is_retryable(error) is retryable


def test_openai_style_errors_are_retried_too():
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    def status(code):
        return openai.APIStatusError("x", response=httpx.Response(code, request=request), body=None)

    assert is_retryable(openai.APITimeoutError(request))
    assert is_retryable(openai.APIConnectionError(request=request))
    assert is_retryable(status(429))
    assert is_retryable(status(503))
    assert not is_retryable(status(401))


# --- Cooldown: after an LLM fails, ask the others first for a while --------------


async def test_a_quota_error_sends_later_requests_to_the_fallback_first(monkeypatch):
    api = ScriptedAPI([quota_error()], ["First."], ["Second."]).install(monkeypatch)
    llm = make_llm()

    replies = await ask_turns(llm, 2)

    assert replies[1].text == "Second."
    assert api.models == [MAIN, FALLBACK, FALLBACK]


async def test_a_timeout_sends_the_next_requests_to_the_fallback_first(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."], ["Third."]).install(monkeypatch)

    await ask_turns(make_llm(), 3)

    # One stall on the main model, then straight to the fallback.
    assert api.models == [MAIN, FALLBACK, FALLBACK, FALLBACK]


async def test_the_main_llm_is_asked_first_again_after_the_cooldown(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."], ["Third."]).install(monkeypatch)
    llm = make_llm()
    steps = iter([COOLDOWN_SECS - 1, 2])

    def wait():
        llm._clock.now += next(steps, 0)

    replies = await ask_turns(llm, 3, between=wait)

    assert api.models == [MAIN, FALLBACK, FALLBACK, MAIN]
    assert replies[2].text == "Third."
    assert llm.last_reply_model == MAIN


async def test_one_good_answer_from_the_main_llm_clears_its_record(monkeypatch):
    api = ScriptedAPI(
        [TimeoutError()], ["First."], ["Second."], [TimeoutError()], ["Third."]
    ).install(monkeypatch)
    llm = make_llm()
    steps = iter([COOLDOWN_SECS + 1])

    def wait():
        llm._clock.now += next(steps, 0)

    await ask_turns(llm, 3, between=wait)

    # main stalls, fallback answers; main answers; main stalls again: a first failure.
    assert api.models == [MAIN, FALLBACK, MAIN, MAIN, FALLBACK]
    assert resting_for(llm, MAIN) == COOLDOWN_SECS


async def test_the_cooldown_doubles_while_the_main_llm_keeps_failing(monkeypatch):
    ModelAPI(main_model=[TimeoutError()], fallback_model=["Fine."]).install(monkeypatch)
    llm = make_llm()
    rests = []

    def note_and_wait():
        rests.append(resting_for(llm, MAIN))
        llm._clock.now += resting_for(llm, MAIN) + 1

    await ask_turns(llm, 5, between=note_and_wait)

    assert rests == [60.0, 120.0, 240.0, MAX_COOLDOWN_SECS, MAX_COOLDOWN_SECS]


async def test_a_main_llm_that_stalls_every_time_costs_one_stall_not_one_per_turn(monkeypatch):
    """The live call on 2026-12-08: gemini-3.6-flash stalled on nearly every turn."""
    api = ModelAPI(main_model=[TimeoutError()], fallback_model=["Fine."]).install(monkeypatch)
    llm = make_llm()

    def ten_seconds():
        llm._clock.now += 10

    replies = await ask_turns(llm, 6, between=ten_seconds)

    assert [r.text for r in replies] == ["Fine."] * 6
    assert api.models == [MAIN] + [FALLBACK] * 6


async def test_when_the_fallback_fails_during_the_cooldown_the_main_llm_still_answers(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], [server_error()], ["Second."]).install(
        monkeypatch
    )
    llm = make_llm()

    replies = await ask_turns(llm, 2)

    assert api.models == [MAIN, FALLBACK, FALLBACK, MAIN]
    assert replies[1].text == "Second."
    # The main LLM answered, so it goes back to being asked first.
    assert [model_name(m) for m in llm.attempt_order()] == [MAIN, FALLBACK]


async def test_a_quota_error_rests_the_llm_for_longer(monkeypatch):
    ScriptedAPI([quota_error()], ["First."]).install(monkeypatch)
    llm = make_llm()

    await ask_once(llm)

    assert resting_for(llm, MAIN) == QUOTA_COOLDOWN_SECS
    assert QUOTA_COOLDOWN_SECS > COOLDOWN_SECS


async def test_when_both_fail_both_rest_and_are_asked_in_order_again(monkeypatch):
    api = ScriptedAPI([server_error()], [server_error()], ["Hello."]).install(monkeypatch)
    llm = make_llm()

    await ask_turns(llm, 2)

    assert api.models == [MAIN, FALLBACK, MAIN]
    assert llm._failures == [0, 1]


async def test_a_zero_cooldown_always_asks_the_main_llm_first(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."]).install(monkeypatch)

    await ask_turns(make_llm(cooldown_secs=0), 2)

    assert api.models == [MAIN, FALLBACK, MAIN]


async def test_alone_an_llm_has_no_cooldown(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."]).install(monkeypatch)
    llm = make_llm(MAIN)

    await ask_turns(llm, 2)

    assert api.models == [MAIN, MAIN]


def test_the_apology_takes_the_blame_and_stays_short():
    # The old wording, "Sorry, I didn't catch that", blamed the caller for a
    # failure on the bot's side.
    assert "on my end" in FALLBACK_APOLOGY
    assert "catch" not in FALLBACK_APOLOGY
    assert len(FALLBACK_APOLOGY.split()) <= 15


# --- How long a 429 rests an LLM -------------------------------------------------------


def gemini_429(quota_id: str, delay: str) -> ClientError:
    # The shape in the live call on 2026-12-22: the error's JSON inside a string.
    body = '{"error": {"code": 429, "details": [{"quotaId": "%s"}, {"retryDelay": "%s"}]}}'
    return ClientError(429, {"message": body % (quota_id, delay), "status": "Too Many Requests"})


PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
GROQ = "Rate limit reached for model `openai/gpt-oss-120b`: Limit 8000, Used 4845. "


@pytest.mark.parametrize(
    ("error", "secs"),
    [
        (Exception(GROQ + "Please try again in 13.9275s. Need more tokens?"), 13.9275),
        (Exception(GROQ + "Please try again in 7m12.5s. Need more tokens?"), 432.5),
        (Exception(GROQ + "Please try again in 1h2m3s."), 3723),
        (Exception(GROQ + "Please try again in 850ms."), 0.85),
        (gemini_429(PER_MINUTE, "15s"), 15),
        (Exception('429 {"message": "Quota exceeded. Please retry in 25.02s.", "det'), 25.02),
        (Exception("429 requests per day limit exceeded. Please retry in 25.02s."), None),
        (gemini_429(PER_DAY, "15s"), None),
        (quota_error(), None),
        (None, None),
    ],
)
def test_a_429_says_how_long_to_wait(error, secs):
    assert retry_after(error) == (secs if secs is None else pytest.approx(secs))


def test_the_retry_after_header_is_used_when_the_message_has_no_time():
    error = Exception("Too many requests")
    error.response = type("Response", (), {"headers": {"retry-after": "20"}})()

    assert retry_after(error) == 20


async def test_a_per_minute_limit_rests_the_llm_only_as_long_as_it_asks(monkeypatch):
    """The live call on 2026-12-22: a 15 s limit put the LLM aside for 5 minutes."""
    api = ScriptedAPI([gemini_429(PER_MINUTE, "15s")], ["First."], ["Second."], ["Third."]).install(
        monkeypatch
    )
    llm = make_llm()
    steps = iter([10, 7])

    def wait():
        llm._clock.now += next(steps, 0)

    replies = await ask_turns(llm, 3, between=wait)

    assert api.models == [MAIN, FALLBACK, FALLBACK, MAIN]
    assert replies[2].text == "Third."


async def test_a_daily_limit_rests_the_llm_for_the_full_time(monkeypatch):
    ScriptedAPI([gemini_429(PER_DAY, "15s")], ["First."]).install(monkeypatch)
    llm = make_llm()

    await ask_once(llm)

    assert resting_for(llm, MAIN) == QUOTA_COOLDOWN_SECS


def after(llm: FallbackLLM, secs: float):
    """A script step: time passes while the model works."""

    def step():
        llm._clock.now += secs

    return step


async def test_a_rate_limited_llm_is_asked_again_once_its_wait_is_over(monkeypatch):
    """The live call on 2026-12-22: Groq was free again, and the call was handed over."""
    llm = make_llm(MAIN, FALLBACK, "third-model")
    api = ScriptedAPI(
        [gemini_429(PER_MINUTE, "2s")],
        [after(llm, 5), TimeoutError()],
        [after(llm, 1), server_error()],
        ["Hello."],
    ).install(monkeypatch)

    reply = await ask_once(llm)

    assert api.models == [MAIN, FALLBACK, "third-model", MAIN]
    assert reply.text == "Hello."
    assert (reply.starts, reply.ends) == (1, 1)
    assert reply.errors == []


async def test_it_is_not_asked_again_while_it_still_has_to_wait(monkeypatch):
    api = ScriptedAPI([gemini_429(PER_MINUTE, "15s")], [server_error()]).install(monkeypatch)

    reply = await ask_once(make_llm())

    assert api.models == [MAIN, FALLBACK]
    assert len(reply.errors) == 1


async def test_a_rate_limited_llm_gets_one_second_chance_not_more(monkeypatch):
    llm = make_llm()
    api = ScriptedAPI(
        [gemini_429(PER_MINUTE, "1s")],
        [after(llm, 3), server_error()],
        [gemini_429(PER_MINUTE, "1s")],
    ).install(monkeypatch)

    reply = await ask_once(llm)

    assert api.models == [MAIN, FALLBACK, MAIN]
    assert len(reply.errors) == 1


async def test_a_second_chance_needs_time_left_in_the_budget(monkeypatch):
    llm = make_llm()  # two LLMs: ten seconds
    api = ScriptedAPI([gemini_429(PER_MINUTE, "1s")], [after(llm, 11), server_error()]).install(
        monkeypatch
    )

    reply = await ask_once(llm)

    assert api.models == [MAIN, FALLBACK]
    assert len(reply.errors) == 1
