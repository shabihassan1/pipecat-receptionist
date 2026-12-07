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
    FALLBACK_APOLOGY,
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


def make_llm(fallback=FALLBACK) -> ResilientGoogleLLMService:
    return ResilientGoogleLLMService(
        api_key="test-key",
        fallback_model=fallback,
        stream_idle_timeout_secs=5.0,
        settings=ResilientGoogleLLMService.Settings(model=MAIN, system_instruction="test"),
    )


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
