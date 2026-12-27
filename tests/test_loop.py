# Copyright (c) 2026 MNKT
"""Tests for the shared tool-call loop, driven by the scripted FakeLLMClient."""

import logging
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest

from marvin import settings
from marvin.definitions import DEFAULT_MAX_TOOL_ITERATIONS
from marvin.llm.base import LLMMessage, MessageRole, ToolCall, ToolChoice
from marvin.llm.retry import ErrorClass
from marvin.loop import (
    CONTINUE_PROMPT,
    MAX_CONTINUATIONS,
    REISSUE_TOOL_CALL,
    STEP_LIMIT_PROMPT,
    FailureReason,
    RunOutcome,
    run_tool_loop,
)
from marvin.settings import TOOL_OUTPUT_MAX_BYTES, TOOL_OUTPUT_MAX_LINES
from marvin.tools import ToolRegistry
from marvin.tools.base import BaseTool, ToolParameter, ToolResult
from marvin.tools.builtin import CalculatorTool
from marvin.tools.coding import ExecTool
from marvin.tools.truncate import measure
from tests.fake_llm import (
    FakeLLMClient,
    RecordingTool,
    fake_max_tokens,
    fake_provider_error,
    fake_retry_policy,
    fake_text,
    fake_tool_call,
    fake_tool_calls,
)
from tests.notices import HEAD_NOTICE

if TYPE_CHECKING:
    from marvin.loop import BeforeToolCall

QUESTION = LLMMessage.user("What is 2 + 2?")
CONTINUE = LLMMessage.user(CONTINUE_PROMPT)
HAND_OFF = LLMMessage.user(STEP_LIMIT_PROMPT)


class RaisingTool(BaseTool):
    """Raises inside `execute`, which `ToolRegistry.execute` catches."""

    name = "raising"
    description = "Always raises."
    parameters = []

    async def execute(self, **kwargs: Any) -> ToolResult:
        raise RuntimeError("tool exploded")


class BadSchemaTool(BaseTool):
    """Raises in `validate_params`, before the tool body runs."""

    name = "bad_schema"
    description = "Parameter validation raises."
    parameters = []

    def validate_params(self, params: dict[str, Any]) -> tuple[bool, str | None]:
        raise ValueError("schema exploded")

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult.success("unreachable")


LONG_OUTPUT = "".join(f"{n}\n" for n in range(1, 200_001))  # 200,000 lines, about 1.3 MB


class LongOutputTool(BaseTool):
    """Returns 200,000 lines; with `fail`, as the partial output of a failed call."""

    name = "long_output"
    description = "Prints a lot."
    parameters = [ToolParameter(name="fail", type="boolean", description="Fail.", required=False, default=False)]

    async def execute(self, fail: bool = False) -> ToolResult:
        if fail:
            return ToolResult.from_error("Printed too much.", output=LONG_OUTPUT)
        return ToolResult.success(LONG_OUTPUT)


def _within_the_cap(content: str) -> bool:
    lines, size = measure(content)
    return lines <= TOOL_OUTPUT_MAX_LINES and size <= TOOL_OUTPUT_MAX_BYTES


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(RaisingTool())
    registry.register(BadSchemaTool())
    return registry


async def _run_one_call(
    registry: ToolRegistry,
    name: str,
    arguments: dict[str, Any],
    before_tool_call: BeforeToolCall | None = None,
) -> LLMMessage:
    """Run a loop whose model calls one tool, then answers; return the tool result message the model received."""
    call = fake_tool_call(name, arguments)
    client = FakeLLMClient([fake_tool_calls(call), fake_text("done")])

    result = await run_tool_loop(
        client, [QUESTION], registry.to_anthropic_tools(), registry, before_tool_call=before_tool_call
    )

    assert result.text == "done"
    assert len(client.requests) == 2
    tool_result = client.requests[1].messages[-1]
    assert tool_result is result.history[-1]
    assert (tool_result.role, tool_result.tool_call_id, tool_result.name) == (MessageRole.TOOL, call.id, name)
    return tool_result


class TestRunToolLoop:
    @pytest.mark.asyncio
    async def test_final_answer_without_tool_calls(self, registry: ToolRegistry) -> None:
        answer = fake_text("4")
        client = FakeLLMClient([answer])
        messages = [QUESTION]
        tools = registry.to_anthropic_tools()

        result = await run_tool_loop(client, messages, tools, registry)

        assert result.response is answer
        assert (result.outcome, result.reason, result.text) == (RunOutcome.SUCCEEDED, None, "4")
        assert result.succeeded
        assert len(client.requests) == 1
        assert client.requests[0].messages == [QUESTION]
        assert client.requests[0].tools == tools
        assert result.history == [QUESTION]
        assert result.history is not messages
        assert messages == [QUESTION]

    @pytest.mark.asyncio
    async def test_one_tool_round_trip(self, registry: ToolRegistry) -> None:
        call = fake_tool_call("calculator", {"expression": "2 + 2"})
        client = FakeLLMClient([fake_tool_calls(call, content="Let me check."), fake_text("2 + 2 = 4")])
        messages = [QUESTION]

        result = await run_tool_loop(client, messages, registry.to_anthropic_tools(), registry)

        assert (result.outcome, result.text) == (RunOutcome.SUCCEEDED, "2 + 2 = 4")
        assert len(client.requests) == 2
        user, assistant, tool_result = client.requests[1].messages
        assert user == QUESTION
        assert (assistant.role, assistant.content, assistant.tool_calls) == (
            MessageRole.ASSISTANT,
            "Let me check.",
            [call],
        )
        assert (tool_result.role, tool_result.tool_call_id, tool_result.name, tool_result.content) == (
            MessageRole.TOOL,
            call.id,
            "calculator",
            "4",
        )
        assert not tool_result.is_error
        # The final answer is not appended to the history; AgentRunner.chat appends it.
        assert result.history == [user, assistant, tool_result]
        assert messages == [QUESTION]

    @pytest.mark.asyncio
    async def test_several_tool_calls_in_one_turn(self, registry: ToolRegistry) -> None:
        first = fake_tool_call("calculator", {"expression": "2 + 2"})
        second = fake_tool_call("calculator", {"expression": "3 * 3"})
        client = FakeLLMClient([fake_tool_calls(first, second), fake_text("4 and 9")])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        history = result.history
        assert len(client.requests) == 2
        assert [m.role for m in history] == [
            MessageRole.USER,
            MessageRole.ASSISTANT,
            MessageRole.TOOL,
            MessageRole.TOOL,
        ]
        assert history[1].tool_calls == [first, second]
        assert [(m.tool_call_id, m.content) for m in history[2:]] == [(first.id, "4"), (second.id, "9")]

    @pytest.mark.asyncio
    async def test_unknown_tool_lists_the_available_tools(self, registry: ToolRegistry) -> None:
        tool_result = await _run_one_call(registry, "nope", {})

        assert tool_result.is_error
        assert tool_result.content == "Error: Tool 'nope' not found. Available tools: calculator, raising, bad_schema."

    @pytest.mark.asyncio
    async def test_invalid_arguments_ask_for_a_corrected_call(self, registry: ToolRegistry) -> None:
        tool_result = await _run_one_call(registry, "calculator", {})

        assert tool_result.is_error
        assert tool_result.content == (
            "Error: Invalid arguments for tool 'calculator': Missing required parameter: expression. "
            "Fix the arguments and call the tool again."
        )

    @pytest.mark.asyncio
    async def test_tool_exception_is_reported(self, registry: ToolRegistry) -> None:
        tool_result = await _run_one_call(registry, "raising", {})

        assert tool_result.is_error
        assert tool_result.content == "Error: tool exploded"

    @pytest.mark.asyncio
    async def test_error_outside_the_tool_body_is_reported(self, registry: ToolRegistry) -> None:
        tool_result = await _run_one_call(registry, "bad_schema", {})

        assert tool_result.is_error
        assert tool_result.content == "Error: schema exploded"

    @pytest.mark.asyncio
    async def test_registry_failure_is_reported(self, registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(registry, "execute", AsyncMock(side_effect=RuntimeError("registry exploded")))

        tool_result = await _run_one_call(registry, "calculator", {"expression": "2 + 2"})

        assert tool_result.is_error
        assert tool_result.content == "Error executing tool: registry exploded"

    @pytest.mark.asyncio
    async def test_an_oversized_tool_result_reaches_the_model_capped(self, registry: ToolRegistry) -> None:
        registry.register(LongOutputTool())

        tool_result = await _run_one_call(registry, "long_output", {})

        assert _within_the_cap(tool_result.content)
        assert tool_result.content.startswith("1\n2\n3\n")
        assert HEAD_NOTICE.fullmatch(tool_result.content.rsplit("\n", 1)[1])

    @pytest.mark.asyncio
    async def test_an_oversized_error_result_reaches_the_model_capped(self, registry: ToolRegistry) -> None:
        registry.register(LongOutputTool())

        tool_result = await _run_one_call(registry, "long_output", {"fail": True})

        assert tool_result.is_error
        assert _within_the_cap(tool_result.content)
        *_, notice, blank, error = tool_result.content.split("\n")
        assert HEAD_NOTICE.fullmatch(notice)
        assert (blank, error) == ("", "Error: Printed too much.")

    @pytest.mark.asyncio
    async def test_an_oversized_registry_failure_reaches_the_model_capped(
        self, registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(registry, "execute", AsyncMock(side_effect=RuntimeError(LONG_OUTPUT)))

        tool_result = await _run_one_call(registry, "calculator", {"expression": "2 + 2"})

        assert tool_result.is_error
        assert _within_the_cap(tool_result.content)
        assert tool_result.content.startswith("Error executing tool: 1\n2\n")

    @pytest.mark.asyncio
    async def test_non_zero_exit_reports_the_exit_code(self, registry: ToolRegistry) -> None:
        registry.register(ExecTool())

        tool_result = await _run_one_call(registry, "exec", {"command": "echo partial; exit 3"})

        # The partial output comes first, the error last.
        assert tool_result.is_error
        assert tool_result.content.startswith("partial\n")
        assert tool_result.content.endswith("Error: Command exited with code 3.")

    @pytest.mark.asyncio
    async def test_step_limit_ends_with_a_hand_off_turn(self, registry: ToolRegistry) -> None:
        tools = registry.to_anthropic_tools()
        client = FakeLLMClient(
            [
                fake_tool_calls(fake_tool_call("calculator", {"expression": "1 + 1"})),
                fake_tool_calls(fake_tool_call("calculator", {"expression": "2 + 2"})),
                fake_text("Done: 1 + 1 and 2 + 2. Remaining: the answer."),
            ]
        )

        result = await run_tool_loop(
            client,
            [QUESTION],
            tools,
            registry,
            system_prompt="Be brief.",
            temperature=0.2,
            max_tokens=256,
            max_iterations=2,
        )

        # The run did not finish: its output is the hand-off summary.
        assert (result.outcome, result.reason, result.text) == (
            RunOutcome.FAILED,
            FailureReason.STEP_LIMIT,
            "Done: 1 + 1 and 2 + 2. Remaining: the answer.",
        )
        # max_iterations calls, then the hand-off turn: it keeps the tool definitions, but no tool may be called.
        assert [(request.tools, request.tool_choice) for request in client.requests] == [
            (tools, ToolChoice.AUTO),
            (tools, ToolChoice.AUTO),
            (tools, ToolChoice.NONE),
        ]
        for request in client.requests:
            assert (request.system_prompt, request.temperature, request.max_tokens) == ("Be brief.", 0.2, 256)
        assert [m.content for m in result.history if m.role == MessageRole.TOOL] == ["2", "4"]
        assert client.requests[2].messages[-1] == HAND_OFF
        assert client.requests[2].messages == result.history

    @pytest.mark.asyncio
    async def test_step_limit_defaults_to_default_max_tool_iterations(self, registry: ToolRegistry) -> None:
        tool_turns = [
            fake_tool_calls(fake_tool_call("calculator", {"expression": "1 + 1"}))
            for _ in range(DEFAULT_MAX_TOOL_ITERATIONS)
        ]
        client = FakeLLMClient([*tool_turns, fake_text("Hand-off.")])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.reason, result.text) == (FailureReason.STEP_LIMIT, "Hand-off.")
        assert len(client.requests) == DEFAULT_MAX_TOOL_ITERATIONS + 1

    @pytest.mark.asyncio
    async def test_hand_off_is_the_output_after_a_truncated_turn(self, registry: ToolRegistry) -> None:
        tools = registry.to_anthropic_tools()
        client = FakeLLMClient([fake_max_tokens("The answer"), fake_text("Hand-off: the answer is 4.")])

        result = await run_tool_loop(client, [QUESTION], tools, registry, max_iterations=1)

        # The hand-off answers STEP_LIMIT_PROMPT, not CONTINUE_PROMPT: the cut-off text stays in the history only.
        assert (result.outcome, result.reason, result.text) == (
            RunOutcome.FAILED,
            FailureReason.STEP_LIMIT,
            "Hand-off: the answer is 4.",
        )
        assert (client.requests[1].tools, client.requests[1].tool_choice) == (tools, ToolChoice.NONE)
        assert client.requests[1].messages == [QUESTION, LLMMessage.assistant("The answer"), CONTINUE, HAND_OFF]

    @pytest.mark.asyncio
    async def test_tool_call_in_the_hand_off_turn_is_not_run(
        self, registry: ToolRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A provider without tool choice none (Ollama) can still return a tool call on the hand-off turn.
        recorder = RecordingTool("recording")
        registry.register(recorder)
        client = FakeLLMClient(
            [
                fake_tool_calls(fake_tool_call("recording", {"step": 1})),
                fake_tool_calls(fake_tool_call("recording", {"step": 2}), content="Hand-off."),
            ]
        )

        with caplog.at_level(logging.WARNING, logger="marvin.loop"):
            result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry, max_iterations=1)

        assert recorder.calls == [{"step": 1}]
        assert (result.outcome, result.reason, result.text) == (
            RunOutcome.FAILED,
            FailureReason.STEP_LIMIT,
            "Hand-off.",
        )
        # The call is dropped from the last turn, so a history built from it has no unanswered tool call.
        assert result.response.tool_calls == []
        assert result.history[-1] == HAND_OFF
        assert "Not running 1 tool call(s) from the step-limit hand-off turn" in caplog.messages

    @pytest.mark.asyncio
    async def test_error_in_the_hand_off_turn_is_an_llm_error(self, registry: ToolRegistry) -> None:
        tools = registry.to_anthropic_tools()
        client = FakeLLMClient(
            [
                fake_tool_calls(fake_tool_call("calculator", {"expression": "2 + 2"})),
                fake_provider_error(ErrorClass.CONTEXT_OVERFLOW),
            ]
        )

        result = await run_tool_loop(client, [QUESTION], tools, registry, max_iterations=1)

        assert (result.outcome, result.reason, result.error_class, result.text) == (
            RunOutcome.FAILED,
            FailureReason.LLM_ERROR,
            ErrorClass.CONTEXT_OVERFLOW,
            "",
        )
        assert [(request.tools, request.tool_choice) for request in client.requests] == [
            (tools, ToolChoice.AUTO),
            (tools, ToolChoice.NONE),
        ]

    @pytest.mark.asyncio
    async def test_llm_error_fails_the_run(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_provider_error(ErrorClass.QUOTA)])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert result.response is None
        assert (result.outcome, result.reason, result.detail) == (
            RunOutcome.FAILED,
            FailureReason.LLM_ERROR,
            "quota: scripted error (after 1 attempt)",
        )
        assert (result.error_class, result.attempts) == (ErrorClass.QUOTA, 1)
        assert not result.succeeded
        # The error message is the failure's detail: it is neither output nor a turn in the history.
        assert result.text == ""
        assert result.history == [QUESTION]
        assert len(client.requests) == 1

    @pytest.mark.asyncio
    async def test_llm_error_after_a_tool_round(self, registry: ToolRegistry) -> None:
        call = fake_tool_call("calculator", {"expression": "2 + 2"})
        client = FakeLLMClient([fake_tool_calls(call), fake_provider_error(ErrorClass.FATAL)])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.reason, result.error_class) == (FailureReason.LLM_ERROR, ErrorClass.FATAL)
        assert len(client.requests) == 2
        # The tool ran before the error.
        assert [(m.role, m.content) for m in result.history] == [
            (MessageRole.USER, QUESTION.content),
            (MessageRole.ASSISTANT, ""),
            (MessageRole.TOOL, "4"),
        ]

    @pytest.mark.asyncio
    async def test_llm_error_keeps_the_earlier_partial_text(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_max_tokens("The answer"), fake_provider_error(ErrorClass.FATAL)])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.reason, result.text) == (FailureReason.LLM_ERROR, "The answer")

    @pytest.mark.asyncio
    async def test_llm_error_is_logged_with_its_traceback(
        self, registry: ToolRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        error = fake_provider_error(ErrorClass.FATAL)

        with caplog.at_level(logging.ERROR, logger="marvin.loop"):
            await run_tool_loop(FakeLLMClient([error]), [QUESTION], None, registry)

        [record] = caplog.records
        assert record.getMessage() == "LLM call failed: fatal: scripted error (after 1 attempt)"
        assert record.exc_info is not None
        assert record.exc_info[1] is error

    @pytest.mark.asyncio
    async def test_transient_errors_are_retried_in_every_turn(self, registry: ToolRegistry) -> None:
        tools = registry.to_anthropic_tools()
        client = FakeLLMClient(
            [
                fake_provider_error(ErrorClass.TRANSIENT),
                fake_tool_calls(fake_tool_call("calculator", {"expression": "2 + 2"})),
                fake_provider_error(ErrorClass.TRANSIENT),
                fake_provider_error(ErrorClass.TRANSIENT),
                fake_text("4"),
            ]
        )
        policy, delays = fake_retry_policy()

        result = await run_tool_loop(client, [QUESTION], tools, registry, max_iterations=2, retry_policy=policy)

        # A retry is not an iteration, and each turn starts with a full retry budget.
        assert (result.outcome, result.text) == (RunOutcome.SUCCEEDED, "4")
        assert delays == [2, 2, 4]
        assert [request.tools for request in client.requests] == [tools] * 5

    @pytest.mark.asyncio
    async def test_transient_error_is_retried_in_the_final_call(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_provider_error(ErrorClass.TRANSIENT), fake_text("Stopping here.")])
        policy, delays = fake_retry_policy()

        result = await run_tool_loop(client, [QUESTION], None, registry, max_iterations=0, retry_policy=policy)

        assert (result.reason, result.text, delays) == (FailureReason.STEP_LIMIT, "Stopping here.", [2])

    @pytest.mark.asyncio
    async def test_exhausted_retries_fail_the_run_with_the_last_error_class(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_provider_error(ErrorClass.TRANSIENT) for _ in range(3)])
        policy, delays = fake_retry_policy(max_retries=2)

        result = await run_tool_loop(client, [QUESTION], None, registry, retry_policy=policy)

        assert (result.outcome, result.reason) == (RunOutcome.FAILED, FailureReason.LLM_ERROR)
        assert (result.error_class, result.attempts) == (ErrorClass.TRANSIENT, 3)
        assert delays == [2, 4]

    @pytest.mark.asyncio
    async def test_default_retry_policy_comes_from_the_settings(
        self, registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 0)
        client = FakeLLMClient([fake_provider_error(ErrorClass.TRANSIENT)])

        result = await run_tool_loop(client, [QUESTION], None, registry)

        assert (result.error_class, result.attempts) == (ErrorClass.TRANSIENT, 1)

    @pytest.mark.asyncio
    async def test_truncated_tool_calls_are_not_run(self, registry: ToolRegistry) -> None:
        recorder = RecordingTool("recording")
        registry.register(recorder)
        first = fake_tool_call("recording", {"note": "complete"})
        second = fake_tool_call("recording", {"raw": '{"note": "cut o'})
        client = FakeLLMClient([fake_max_tokens("Recording.", first, second), fake_text("Done.")])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert recorder.calls == []
        assert (result.outcome, result.text) == (RunOutcome.SUCCEEDED, "Done.")
        _, assistant, *tool_results = client.requests[1].messages
        assert (assistant.role, assistant.content, assistant.tool_calls) == (
            MessageRole.ASSISTANT,
            "Recording.",
            [first, second],
        )
        assert [(m.role, m.tool_call_id, m.name, m.content, m.is_error) for m in tool_results] == [
            (MessageRole.TOOL, first.id, "recording", REISSUE_TOOL_CALL, True),
            (MessageRole.TOOL, second.id, "recording", REISSUE_TOOL_CALL, True),
        ]

    @pytest.mark.asyncio
    async def test_truncated_text_is_continued(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_max_tokens("The answer"), fake_max_tokens(" is"), fake_text(" 4.")])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.outcome, result.reason, result.text) == (RunOutcome.SUCCEEDED, None, "The answer is 4.")
        assert client.requests[2].messages == [
            QUESTION,
            LLMMessage.assistant("The answer"),
            CONTINUE,
            LLMMessage.assistant(" is"),
            CONTINUE,
        ]
        assert result.history == client.requests[2].messages

    @pytest.mark.asyncio
    async def test_empty_truncated_turn_adds_no_assistant_message(self, registry: ToolRegistry) -> None:
        # The Anthropic API rejects an empty assistant message with a 400.
        client = FakeLLMClient([fake_max_tokens(""), fake_text("4")])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.outcome, result.reason, result.text) == (RunOutcome.SUCCEEDED, None, "4")
        assert client.requests[1].messages == [QUESTION, CONTINUE]

    @pytest.mark.asyncio
    async def test_empty_truncated_turns_still_end_with_output_limit(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_max_tokens("") for _ in range(MAX_CONTINUATIONS + 1)])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.outcome, result.reason, result.text) == (RunOutcome.FAILED, FailureReason.OUTPUT_LIMIT, "")
        assert client.requests[-1].messages == [QUESTION] + [CONTINUE] * MAX_CONTINUATIONS

    @pytest.mark.asyncio
    async def test_too_many_truncations_in_a_row_fail_with_output_limit(self, registry: ToolRegistry) -> None:
        # A truncated tool-call turn counts like a truncated text turn.
        truncated_call = fake_max_tokens("", fake_tool_call("calculator", {"raw": '{"expression": "2 +'}))
        parts = [f"part {n}. " for n in range(MAX_CONTINUATIONS)]
        client = FakeLLMClient([truncated_call, *(fake_max_tokens(part) for part in parts)])

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.outcome, result.reason) == (RunOutcome.FAILED, FailureReason.OUTPUT_LIMIT)
        assert len(client.requests) == MAX_CONTINUATIONS + 1
        assert result.text == "".join(parts)
        # As in every run, the last turn is not in the history.
        assert result.history == client.requests[-1].messages

    @pytest.mark.asyncio
    async def test_a_complete_turn_resets_the_truncation_count(self, registry: ToolRegistry) -> None:
        call = fake_tool_call("calculator", {"expression": "2 + 2"})
        parts = [f"part {n}. " for n in range(MAX_CONTINUATIONS)]
        client = FakeLLMClient(
            [
                fake_max_tokens("Let me "),
                fake_tool_calls(call),
                *(fake_max_tokens(part) for part in parts),
                fake_text("Done."),
            ]
        )

        result = await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)

        assert (result.outcome, result.reason) == (RunOutcome.SUCCEEDED, None)
        assert len(client.requests) == MAX_CONTINUATIONS + 3
        # Text from before the tool turn is not part of the answer.
        assert result.text == "".join(parts) + "Done."

    @pytest.mark.asyncio
    async def test_extra_generate_call_fails_loudly(self, registry: ToolRegistry) -> None:
        client = FakeLLMClient([fake_tool_calls(fake_tool_call("calculator", {"expression": "2 + 2"}))])

        with pytest.raises(AssertionError, match="no scripted response left"):
            await run_tool_loop(client, [QUESTION], registry.to_anthropic_tools(), registry)


class TestBeforeToolCall:
    @pytest.fixture
    def recording(self, registry: ToolRegistry) -> RecordingTool:
        tool = RecordingTool("recording")
        registry.register(tool)
        return tool

    @pytest.mark.asyncio
    async def test_rejected_call_is_not_executed(self, registry: ToolRegistry, recording: RecordingTool) -> None:
        seen: list[ToolCall] = []

        async def reject(call: ToolCall) -> str | None:
            seen.append(call)
            return f"{call.name} is paused"

        tool_result = await _run_one_call(registry, "recording", {"path": "a"}, before_tool_call=reject)

        assert recording.calls == []
        assert [(call.name, call.arguments) for call in seen] == [("recording", {"path": "a"})]
        assert tool_result.content == "Error: recording is paused"

    @pytest.mark.asyncio
    async def test_a_long_rejection_reason_is_capped(self, registry: ToolRegistry) -> None:
        async def reject(_call: ToolCall) -> str | None:
            return "x" * (2 * TOOL_OUTPUT_MAX_BYTES)

        tool_result = await _run_one_call(registry, "recording", {"path": "a"}, before_tool_call=reject)

        assert len(tool_result.content.encode()) <= TOOL_OUTPUT_MAX_BYTES

    @pytest.mark.asyncio
    async def test_call_runs_when_the_hook_returns_none(self, registry: ToolRegistry, recording: RecordingTool) -> None:
        async def allow(_call: ToolCall) -> str | None:
            return None

        tool_result = await _run_one_call(registry, "recording", {"path": "a"}, before_tool_call=allow)

        assert recording.calls == [{"path": "a"}]
        assert tool_result.content == "recording ran"

    @pytest.mark.asyncio
    async def test_raising_hook_skips_the_tool(self, registry: ToolRegistry, recording: RecordingTool) -> None:
        async def broken(_call: ToolCall) -> str | None:
            raise RuntimeError("policy exploded")

        tool_result = await _run_one_call(registry, "recording", {}, before_tool_call=broken)

        assert recording.calls == []
        assert tool_result.content == "Error executing tool: policy exploded"
