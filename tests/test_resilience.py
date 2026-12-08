"""The LLM recovers from failed requests instead of leaving the caller in silence.

The Gemini API is replaced by scripted streams, so these tests need no key or network.
"""

import asyncio

import pytest
from google.genai.errors import ClientError, ServerError
from pipecat.frames.frames import ErrorFrame, LLMTextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService

from receptionist.resilience import (
    COOLDOWN_SECS,
    FALLBACK_APOLOGY,
    MAX_COOLDOWN_SECS,
    QUOTA_COOLDOWN_SECS,
    ResilientGoogleLLMService,
    _spoken_text,
    _text_chunk,
    is_retryable,
)

MAIN, FALLBACK = "main-model", "fallback-model"


def server_error() -> ServerError:
    return ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "busy"}})


def quota_error() -> ClientError:
    return ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}})


def bad_request() -> ClientError:
    return ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT"}})


class ScriptedAPI:
    """Stands in for the parent's streamed response: one script per request.

    A script is a list of text pieces, where an exception instance is raised at
    that point of the stream instead of yielding text.
    """

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.models: list[str] = []
        self.timeouts: list[float] = []

    def install(self, monkeypatch):
        api = self

        async def fake_stream_response(service, context):
            api.models.append(service._settings.model)
            api.timeouts.append(service._stream_idle_timeout_secs)
            for item in api.scripts.pop(0):
                if isinstance(item, BaseException):
                    raise item
                yield _text_chunk(item)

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
            model = str(service._settings.model)
            api.models.append(model)
            for item in api.scripts[model]:
                if isinstance(item, BaseException):
                    raise item
                yield _text_chunk(item)

        monkeypatch.setattr(GoogleLLMService, "_stream_response", fake_stream_response)
        return self


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_llm(fallback=FALLBACK, **kwargs) -> ResilientGoogleLLMService:
    llm = ResilientGoogleLLMService(
        api_key="test-key",
        fallback_model=fallback,
        stream_idle_timeout_secs=5.0,
        settings=ResilientGoogleLLMService.Settings(model=MAIN, system_instruction="test"),
        **kwargs,
    )
    llm._clock = FakeClock()
    return llm


async def collect(llm: ResilientGoogleLLMService) -> tuple[str, list[str]]:
    errors: list[str] = []

    async def record_error(error_msg, **_):
        errors.append(error_msg)

    llm.push_error = record_error
    text = ""
    async for chunk in llm._stream_response(LLMContext()):
        text += _spoken_text(chunk)
    return text, errors


def run(coro):
    return asyncio.run(coro)


def test_a_good_stream_passes_through(monkeypatch):
    api = ScriptedAPI(["We open ", "at seven. ", "See you then."]).install(monkeypatch)

    text, errors = run(collect(make_llm()))

    assert text == "We open at seven. See you then."
    assert api.models == [MAIN]
    assert errors == []


def test_503_before_any_text_retries_on_the_fallback(monkeypatch):
    api = ScriptedAPI([server_error()], ["We open at seven."]).install(monkeypatch)
    llm = make_llm()

    text, errors = run(collect(llm))

    assert text == "We open at seven."
    assert api.models == [MAIN, FALLBACK]
    assert errors == []
    assert llm.last_reply_model == FALLBACK


def test_503_mid_stream_drops_the_partial_text_and_retries(monkeypatch):
    # What the first live call hit: two tokens, then 503. The caller must not
    # hear "I am" followed by a different answer.
    api = ScriptedAPI(["I ", "am", server_error()], ["We open at seven."]).install(monkeypatch)

    text, _ = run(collect(make_llm()))

    assert text == "We open at seven."
    assert api.models == [MAIN, FALLBACK]


def test_a_timeout_is_retried(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["Hello."]).install(monkeypatch)

    text, _ = run(collect(make_llm()))

    assert text == "Hello."
    assert api.models == [MAIN, FALLBACK]


def test_when_every_attempt_fails_the_bot_apologizes(monkeypatch):
    api = ScriptedAPI([server_error()], [server_error()]).install(monkeypatch)

    llm = make_llm()
    text, errors = run(collect(llm))

    assert text == FALLBACK_APOLOGY
    assert llm.last_reply_model is None
    assert api.models == [MAIN, FALLBACK]
    assert len(errors) == 1
    assert "apology" in errors[0]


def test_failure_after_a_spoken_sentence_ends_the_reply(monkeypatch):
    api = ScriptedAPI(["We open at seven. ", "On Sat", server_error()]).install(monkeypatch)

    text, errors = run(collect(make_llm()))

    # The sentence already released stays; the broken one is never sent to TTS.
    assert text == "We open at seven. "
    assert api.models == [MAIN]
    assert len(errors) == 1


def test_a_permanent_error_is_not_retried(monkeypatch):
    api = ScriptedAPI([bad_request()]).install(monkeypatch)

    with pytest.raises(ClientError):
        run(collect(make_llm()))
    assert api.models == [MAIN]


def test_without_a_fallback_the_main_model_is_retried(monkeypatch):
    api = ScriptedAPI([server_error()], ["Hello."]).install(monkeypatch)

    text, _ = run(collect(make_llm(fallback=None)))

    assert text == "Hello."
    assert api.models == [MAIN, MAIN]


def test_a_quota_error_sends_later_requests_to_the_fallback_first(monkeypatch):
    api = ScriptedAPI([quota_error()], ["First."], ["Second."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))
    text, _ = run(collect(llm))

    assert text == "Second."
    assert api.models == [MAIN, FALLBACK, FALLBACK]


def test_a_fast_failure_leaves_the_fallback_the_rest_of_the_budget(monkeypatch):
    api = ScriptedAPI([quota_error()], ["Hello."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))

    # The budget is twice the 5 s timeout; the 429 came back almost at once.
    assert api.timeouts[0] == 5.0
    assert 9.5 < api.timeouts[1] <= 10.0
    assert llm._stream_idle_timeout_secs == 5.0


def test_the_main_model_is_restored_after_each_attempt(monkeypatch):
    ScriptedAPI([server_error()], ["Hello."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))

    assert llm._settings.model == MAIN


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


def test_the_pipeline_sees_only_the_recovered_reply(monkeypatch):
    """The full path through Pipecat's own response handling, as in a call."""
    ScriptedAPI(["I ", "am", server_error()], ["We open ", "at seven."]).install(monkeypatch)
    llm = make_llm()
    pushed = []

    async def capture(frame, *args, **kwargs):
        pushed.append(frame)

    llm.push_frame = capture
    run(llm._process_context(LLMContext()))

    spoken = "".join(f.text for f in pushed if isinstance(f, LLMTextFrame))
    assert spoken == "We open at seven."
    assert not any(isinstance(f, ErrorFrame) for f in pushed)


# Cooldown: after the main model fails, ask the fallback first for a while.


def test_a_timeout_sends_the_next_requests_to_the_fallback_first(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."], ["Third."]).install(monkeypatch)
    llm = make_llm()

    for _ in range(3):
        run(collect(llm))

    # One stall on the main model, then straight to the fallback.
    assert api.models == [MAIN, FALLBACK, FALLBACK, FALLBACK]


def test_a_server_error_sends_the_next_request_to_the_fallback_first(monkeypatch):
    api = ScriptedAPI([server_error()], ["First."], ["Second."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))
    run(collect(llm))

    assert api.models == [MAIN, FALLBACK, FALLBACK]


def test_the_main_model_is_asked_first_again_after_the_cooldown(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."], ["Third."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))
    llm._clock.now += COOLDOWN_SECS - 1
    run(collect(llm))
    llm._clock.now += 2
    text, _ = run(collect(llm))

    assert api.models == [MAIN, FALLBACK, FALLBACK, MAIN]
    assert text == "Third."
    assert llm.last_reply_model == MAIN


def test_one_good_answer_from_the_main_model_clears_its_record(monkeypatch):
    api = ScriptedAPI(
        [TimeoutError()], ["First."], ["Second."], [TimeoutError()], ["Third."]
    ).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))  # main stalls, fallback answers
    llm._clock.now += COOLDOWN_SECS + 1
    run(collect(llm))  # main answers: back to normal
    run(collect(llm))  # main stalls again: a first failure, not a second

    assert api.models == [MAIN, FALLBACK, MAIN, MAIN, FALLBACK]
    assert llm._main_model_resting_until == llm._clock.now + COOLDOWN_SECS


def test_the_cooldown_doubles_while_the_main_model_keeps_failing(monkeypatch):
    ModelAPI(main_model=[TimeoutError()], fallback_model=["Fine."]).install(monkeypatch)
    llm = make_llm()
    rests = []

    for _ in range(5):
        run(collect(llm))  # the main model is asked first and stalls
        rests.append(llm._main_model_resting_until - llm._clock.now)
        llm._clock.now = llm._main_model_resting_until + 1

    assert rests == [60.0, 120.0, 240.0, MAX_COOLDOWN_SECS, MAX_COOLDOWN_SECS]


def test_a_main_model_that_stalls_every_time_costs_one_stall_not_one_per_turn(monkeypatch):
    """The live call on 2026-12-08: gemini-3.6-flash stalled on nearly every turn."""
    api = ModelAPI(main_model=[TimeoutError()], fallback_model=["Fine."]).install(monkeypatch)
    llm = make_llm()

    for _ in range(6):  # six turns, ten seconds apart
        text, _ = run(collect(llm))
        assert text == "Fine."
        llm._clock.now += 10

    assert api.models.count(MAIN) == 1
    assert api.models == [MAIN] + [FALLBACK] * 6


def test_when_the_fallback_fails_during_the_cooldown_the_main_model_still_answers(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], [server_error()], ["Second."]).install(
        monkeypatch
    )
    llm = make_llm()

    run(collect(llm))
    text, _ = run(collect(llm))

    assert api.models == [MAIN, FALLBACK, FALLBACK, MAIN]
    assert text == "Second."
    # The main model answered, so it goes back to being asked first.
    assert llm.attempt_models() == [MAIN, FALLBACK]


def test_a_quota_error_rests_the_main_model_for_longer(monkeypatch):
    ScriptedAPI([quota_error()], ["First."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))

    assert llm._main_model_resting_until - llm._clock.now == QUOTA_COOLDOWN_SECS
    assert QUOTA_COOLDOWN_SECS > COOLDOWN_SECS


def test_a_fallback_failure_does_not_rest_the_main_model(monkeypatch):
    # Only the main model's failure counts; the fallback failing says nothing about it.
    api = ScriptedAPI([server_error()], [server_error()], ["Hello."]).install(monkeypatch)
    llm = make_llm()

    run(collect(llm))  # main fails, fallback fails: the apology
    run(collect(llm))  # cooldown: fallback first

    assert api.models == [MAIN, FALLBACK, FALLBACK]
    assert llm._main_model_failures == 1


def test_a_zero_cooldown_always_asks_the_main_model_first(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."]).install(monkeypatch)
    llm = make_llm(cooldown_secs=0)

    run(collect(llm))
    run(collect(llm))

    assert api.models == [MAIN, FALLBACK, MAIN]


def test_without_a_fallback_there_is_no_cooldown(monkeypatch):
    api = ScriptedAPI([TimeoutError()], ["First."], ["Second."]).install(monkeypatch)
    llm = make_llm(fallback=None)

    run(collect(llm))
    run(collect(llm))

    assert api.models == [MAIN, MAIN, MAIN]


def test_the_apology_takes_the_blame_and_stays_short():
    # The old wording, "Sorry, I didn't catch that", blamed the caller for a
    # failure on the bot's side.
    assert "on my end" in FALLBACK_APOLOGY
    assert "catch" not in FALLBACK_APOLOGY
    assert len(FALLBACK_APOLOGY.split()) <= 15
