# Copyright (c) 2026 MNKT
"""Scripted in-process LLM client for tool-loop tests.

`FakeLLMClient` answers each request with the next queued `LLMResponse`, or raises it when it is
an exception, and records the request. Build the replies with `fake_text`, `fake_tool_calls`,
`fake_max_tokens` and `fake_provider_error`. `fake_retry_policy` retries without sleeping.
`RecordingTool` records each call it receives.
"""

import itertools
from dataclasses import dataclass
from typing import Any

from marvin.llm.base import BaseLLMClient, LLMMessage, LLMResponse, StopReason, ToolCall, ToolChoice
from marvin.llm.retry import ErrorClass, ProviderError, RetryPolicy
from marvin.tools.base import BaseTool, ToolResult

_call_ids = itertools.count(1)


class RecordingTool(BaseTool):
    """A tool named `name` that records the arguments of each call in `calls`."""

    description = "Records each call."
    parameters = []

    def __init__(self, name: str, *, require_approval: bool = False) -> None:
        super().__init__()
        self.name = name
        self.require_approval = require_approval
        self.calls: list[dict[str, Any]] = []

    async def execute(self, **kwargs: Any) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult.success(f"{self.name} ran")


@dataclass
class FakeRequest:
    """One `generate` call received by `FakeLLMClient`."""

    messages: list[LLMMessage]
    system_prompt: str | None
    tools: list[dict[str, Any]] | None
    tool_choice: ToolChoice
    temperature: float
    max_tokens: int


class FakeLLMClient(BaseLLMClient):
    """Returns, or raises, scripted replies in order and records each request in `requests`."""

    def __init__(self, replies: list[LLMResponse | Exception]) -> None:
        super().__init__(model="fake")
        self._replies = list(replies)
        self.requests: list[FakeRequest] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        system_prompt: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: ToolChoice = ToolChoice.AUTO,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        stop_sequences: list[str] | None = None,
    ) -> LLMResponse:
        """Record the request, then return or raise the next scripted reply."""
        self.requests.append(
            FakeRequest(
                messages=list(messages),
                system_prompt=system_prompt,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        if not self._replies:
            raise AssertionError("no scripted response left")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def fake_text(content: str) -> LLMResponse:
    """A final answer: text with no tool calls."""
    return LLMResponse(content=content, stop_reason=StopReason.END_TURN)


def fake_tool_call(name: str, arguments: dict[str, Any], call_id: str | None = None) -> ToolCall:
    """A tool call. `call_id` defaults to a fresh `call_<n>`."""
    return ToolCall(id=call_id or f"call_{next(_call_ids)}", name=name, arguments=arguments)


def fake_tool_calls(*calls: ToolCall, content: str = "") -> LLMResponse:
    """A response that requests `calls`, in order."""
    return LLMResponse(content=content, stop_reason=StopReason.TOOL_USE, tool_calls=list(calls))


def fake_provider_error(
    error_class: ErrorClass, *, status: int | None = None, retry_after: float | None = None
) -> ProviderError:
    """A failed API call, as a provider client raises it."""
    return ProviderError("scripted error", error_class, status_code=status, retry_after=retry_after)


def fake_retry_policy(max_retries: int = 4) -> tuple[RetryPolicy, list[float]]:
    """A policy with the default delays that records them instead of sleeping, and the list it records them in."""
    delays: list[float] = []

    async def record(delay: float) -> None:
        delays.append(delay)

    return RetryPolicy(max_retries, base_delay=2, max_delay=10, max_retry_after=60, sleep=record), delays


def fake_max_tokens(content: str, *calls: ToolCall) -> LLMResponse:
    """A response cut off at the `max_tokens` limit, with any tool calls it had started."""
    return LLMResponse(content=content, stop_reason=StopReason.MAX_TOKENS, tool_calls=list(calls))
