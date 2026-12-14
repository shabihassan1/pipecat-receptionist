"""Scripted stand-ins for the Gemini and OpenAI-style APIs, so whole calls run without a key.

Only the network stream is replaced. Everything above it is the real code:
``FallbackLLM`` (failover, cooldowns), Pipecat's Gemini and OpenAI-style
response handling (function calls, Groq's message roles), Pipecat Flows, the
tool handlers and the calendar.

A script is the list of responses the "model" gives, one per request, in
order. A tool call's arguments can be functions of the last tool result, for
example to pick the first window that ``check_availability`` offered.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import openai
from google.genai.types import Candidate, Content, FunctionCall, GenerateContentResponse, Part
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.openai.llm import OpenAILLMService

from receptionist.resilience import FallbackLLM


@dataclass
class Step:
    text: str | None = None
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    error: BaseException | None = None
    # Seconds the "model" takes before its first chunk.
    delay: float = 0.0


def say(text: str) -> Step:
    return Step(text=text)


def call(tool: str, **arguments: Any) -> Step:
    """A tool call. An argument may be a function of the last tool result."""
    return Step(tool=tool, arguments=arguments)


def call_saying(text: str, tool: str, **arguments: Any) -> Step:
    """A reply with words and a tool call together, as models often give."""
    return Step(text=text, tool=tool, arguments=arguments)


def fail(error: BaseException) -> Step:
    """The request fails with this error, as the API would raise it."""
    return Step(error=error)


def slowly(step: Step, secs: float) -> Step:
    """The same response, after ``secs`` of thinking."""
    step.delay = secs
    return step


@dataclass
class Request:
    """What the model was sent: the tools it was offered, and the system instruction."""

    tools: list[str]
    system_instruction: str
    model: str
    # The conversation as the model saw it.
    messages: list = field(default_factory=list)


def last_tool_result(context: LLMContext | list) -> Any:
    messages = context if isinstance(context, list) else context.get_messages()
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "tool":
            content = message.get("content")
            try:
                return json.loads(content) if isinstance(content, str) else content
            except ValueError:
                return content
    return None


def _chunk(part: Part) -> GenerateContentResponse:
    return GenerateContentResponse(
        candidates=[Candidate(content=Content(role="model", parts=[part]))]
    )


class ScriptedGemini:
    """Answers each request to the Gemini API from a queue of steps."""

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.requests: list[Request] = []

    def next(self, *steps: Step) -> None:
        """Queue the responses for the coming caller turn."""
        self.steps.extend(steps)

    @property
    def exhausted(self) -> bool:
        return not self.steps

    def install(self, monkeypatch) -> ScriptedGemini:
        script = self

        async def stream_response(service, context):
            tools = context.tools
            names = [t.name for t in tools.standard_tools] if tools and tools is not None else []
            script.requests.append(
                Request(
                    names,
                    str(service._settings.system_instruction or ""),
                    str(service._settings.model),
                    list(context.get_messages()),
                )
            )
            if not script.steps:
                raise AssertionError("the model was asked for more responses than scripted")
            step = script.steps.pop(0)
            if step.delay:
                await asyncio.sleep(step.delay)
            if step.error is not None:
                raise step.error
            if step.text is not None and step.tool is not None:
                yield _chunk(Part(text=step.text))
            elif step.text is not None:
                # Stream it in two pieces, as the API does.
                middle = len(step.text) // 2
                for piece in (step.text[:middle], step.text[middle:]):
                    yield _chunk(Part(text=piece))
                return
            result = last_tool_result(context)
            arguments = {
                k: (v(result) if isinstance(v, Callable) else v) for k, v in step.arguments.items()
            }
            yield _chunk(
                Part(
                    function_call=FunctionCall(id=uuid.uuid4().hex, name=step.tool, args=arguments)
                )
            )

        monkeypatch.setattr(GoogleLLMService, "_stream_response", stream_response)
        return self


def gemini(model: str) -> GoogleLLMService:
    """Pipecat's own Gemini service, with no network behind it once a script is installed."""
    return GoogleLLMService(
        api_key="test-key",
        stream_idle_timeout_secs=None,
        settings=GoogleLLMService.Settings(model=model, system_instruction=""),
    )


def scripted_llm(
    fallback_model: str | None = "fallback-model",
    *,
    resilient: bool = True,
    more: list | None = None,
    timeout_secs: float = 5.0,
) -> FallbackLLM | GoogleLLMService:
    """The bot's LLM chain, with no network behind it once a script is installed.

    A main Gemini model, then ``fallback_model``, then any services in ``more``
    (a scripted Groq, say). ``resilient=False`` gives Pipecat's plain
    ``GoogleLLMService`` alone, which like any provider's service reports a
    failed request and says nothing.
    """
    if not resilient:
        return gemini("main-model")
    llms = [gemini("main-model")]
    if fallback_model:
        llms.append(gemini(fallback_model))
    return FallbackLLM([*llms, *(more or [])], timeout_secs=timeout_secs)


# --- OpenAI-style chat completions (OpenAI, Groq, compatible servers) -------


def rate_limited(url: str = "https://api.groq.com/openai/v1/chat/completions") -> openai.APIError:
    """A 429, as the OpenAI SDK raises it when Groq's quota runs out."""
    response = httpx.Response(429, request=httpx.Request("POST", url))
    return openai.RateLimitError("Rate limit reached", response=response, body=None)


def _completion_chunk(model: str, delta: ChoiceDelta) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="chatcmpl-test",
        object="chat.completion.chunk",
        created=0,
        model=model,
        choices=[Choice(index=0, delta=delta, finish_reason=None)],
    )


class _Stream:
    def __init__(self, chunks: list[ChatCompletionChunk]) -> None:
        self._chunks = chunks

    def __aiter__(self):
        async def gen():
            for chunk in self._chunks:
                yield chunk

        return gen()

    async def close(self) -> None:
        pass


class ScriptedOpenAI:
    """Answers each request to an OpenAI-style API from a queue of steps.

    Installed on one service by replacing its API client, so everything that
    builds the request (the tools, the message roles) is Pipecat's own.
    """

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.requests: list[Request] = []
        # Every request's parameters, as the API would have received them.
        self.params: list[dict[str, Any]] = []

    def next(self, *steps: Step) -> None:
        self.steps.extend(steps)

    @property
    def exhausted(self) -> bool:
        return not self.steps

    async def create(self, **params: Any) -> _Stream:
        messages = params.get("messages") or []
        system = next((m["content"] for m in messages if m.get("role") == "system"), "")
        tools = [t["function"]["name"] for t in params.get("tools") or []]
        self.params.append(params)
        self.requests.append(Request(tools, str(system), params["model"], list(messages)))
        if not self.steps:
            raise AssertionError("the model was asked for more responses than scripted")
        step = self.steps.pop(0)
        if step.delay:
            await asyncio.sleep(step.delay)
        if step.error is not None:
            raise step.error
        model = params["model"]
        chunks = []
        if step.text is not None:
            middle = len(step.text) // 2
            for piece in (step.text[:middle], step.text[middle:]):
                chunks.append(_completion_chunk(model, ChoiceDelta(content=piece)))
        if step.tool is not None:
            result = last_tool_result(messages)
            arguments = {
                k: (v(result) if isinstance(v, Callable) else v) for k, v in step.arguments.items()
            }
            call = ChoiceDeltaToolCall(
                index=0,
                id=f"call_{uuid.uuid4().hex[:8]}",
                type="function",
                function=ChoiceDeltaToolCallFunction(
                    name=step.tool, arguments=json.dumps(arguments)
                ),
            )
            chunks.append(_completion_chunk(model, ChoiceDelta(tool_calls=[call])))
        return _Stream(chunks)

    def install(self, llm: OpenAILLMService) -> ScriptedOpenAI:
        script = self

        class Completions:
            async def create(self, **params: Any) -> _Stream:
                return await script.create(**params)

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

            async def close(self) -> None:
                pass

        llm._client = Client()
        return self


def groq(model: str = "openai/gpt-oss-120b") -> GroqLLMService:
    """Pipecat's own Groq service, as the bot builds it, with no network behind it."""
    llm = GroqLLMService(
        api_key="test-key",
        settings=GroqLLMService.Settings(model=model, system_instruction=""),
    )
    llm.supports_developer_role = model.startswith("openai/gpt-oss")
    return llm
