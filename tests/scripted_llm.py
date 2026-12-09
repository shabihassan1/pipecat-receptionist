"""A scripted stand-in for the Gemini API, so whole calls run without a key.

Only the network stream is replaced. Everything above it is the real code:
``ResilientGoogleLLMService`` (retries, fallback), Pipecat's Gemini response
handling (function calls), Pipecat Flows, the tool handlers and the calendar.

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

from google.genai.types import Candidate, Content, FunctionCall, GenerateContentResponse, Part
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.google.llm import GoogleLLMService

from receptionist.resilience import ResilientGoogleLLMService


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


def last_tool_result(context: LLMContext) -> Any:
    for message in reversed(context.get_messages()):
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


def scripted_llm(
    fallback_model: str | None = "fallback-model", *, resilient: bool = True
) -> GoogleLLMService:
    """The bot's real Gemini service, with no network behind it once a script is installed.

    ``resilient=False`` gives Pipecat's plain ``GoogleLLMService``, which like
    the other providers' services reports a failed request and says nothing.
    """
    if not resilient:
        return GoogleLLMService(
            api_key="test-key",
            settings=GoogleLLMService.Settings(model="main-model", system_instruction=""),
        )
    return ResilientGoogleLLMService(
        api_key="test-key",
        fallback_model=fallback_model,
        settings=ResilientGoogleLLMService.Settings(model="main-model", system_instruction=""),
    )
