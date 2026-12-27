# Copyright (c) 2026 MNKT
"""The tool-call loop shared by every LLM provider client."""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any

from marvin.definitions import DEFAULT_MAX_TOOL_ITERATIONS
from marvin.llm.base import BaseLLMClient, LLMMessage, LLMResponse, StopReason, ToolCall, ToolChoice
from marvin.llm.retry import ErrorClass, ProviderError, RetryPolicy, generate_with_retry
from marvin.tools import ToolRegistry
from marvin.tools.truncate import cap_head

logger = logging.getLogger(__name__)

# max_tokens stops in a row that the loop answers with a continuation or a reissue request.
# One more fails the run with output_limit.
MAX_CONTINUATIONS = 3
CONTINUE_PROMPT = (
    "Your response was cut off at the output token limit. "
    "Continue exactly where it stopped, without repeating any of it."
)
REISSUE_TOOL_CALL = (
    "Not run: the response hit the output token limit before this tool call was complete. "
    "Re-issue the tool call with complete arguments."
)
# Sent as the user turn of the step-limit hand-off call.
STEP_LIMIT_PROMPT = (
    "You have reached the step limit for this task and cannot call any more tools. "
    "Reply with a hand-off summary: the work you completed, the work that remains, "
    "and the state of the workspace (branches, uncommitted changes, open PRs)."
)

# Runs before each tool call. A returned string rejects the call: the tool does not run,
# and the model receives `Error: <reason>` as the tool result.
type BeforeToolCall = Callable[[ToolCall], Awaitable[str | None]]


class RunOutcome(StrEnum):
    """How a run ended."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


class FailureReason(StrEnum):
    """Why a run failed."""

    LLM_ERROR = "llm_error"  # an LLM call failed; LoopResult.error_class says how
    STEP_LIMIT = "step_limit"  # max_iterations reached before a final answer
    OUTPUT_LIMIT = "output_limit"  # more than MAX_CONTINUATIONS max_tokens stops in a row


@dataclass
class LoopResult:
    """The end of a run.

    `response` is the last turn as the client returned it, less any tool calls in the step-limit
    hand-off turn, which are not run; None when the LLM call failed. `text` is the run's output:
    the text of the truncated turns since the last tool round, then the last turn's content; at
    the step limit, the hand-off turn's content alone. `history` is the conversation up to, not
    including, the last turn. After a failed LLM call, `detail` is the error, `error_class` its
    class and `attempts` the number of times the call was made.
    """

    response: LLMResponse | None
    text: str
    history: list[LLMMessage]
    outcome: RunOutcome
    reason: FailureReason | None = None
    detail: str = ""
    error_class: ErrorClass | None = None
    attempts: int | None = None

    @property
    def succeeded(self) -> bool:
        """True when the run ended with a final answer."""
        return self.outcome == RunOutcome.SUCCEEDED


async def run_tool_loop(
    client: BaseLLMClient,
    messages: list[LLMMessage],
    tools: list[dict[str, Any]] | None,
    registry: ToolRegistry,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    max_iterations: int = DEFAULT_MAX_TOOL_ITERATIONS,
    before_tool_call: BeforeToolCall | None = None,
    retry_policy: RetryPolicy | None = None,
) -> LoopResult:
    """Generate a response with automatic tool execution.

    1. Send the conversation to the LLM.
    2. If the LLM requests tool calls, pass each to `before_tool_call`, then execute the
       calls it does not reject, in order, through `registry`.
    3. Append the tool results and repeat until a response has no tool calls.

    A failed call is retried when its error is transient; any other error, or running out of
    retries, fails the run (`llm_error`). A response cut off at `max_tokens` gets another
    turn: the model is asked to reissue its tool calls, which are skipped, or to continue its
    text. More than `MAX_CONTINUATIONS` such responses in a row fail the run (`output_limit`).
    Every turn counts toward `max_iterations`; a retry does not. After that many, the loop
    appends `STEP_LIMIT_PROMPT` and makes one hand-off call with the same tools and
    `ToolChoice.NONE`; a tool call in its reply is dropped, not run. The run fails
    (`step_limit`), and the hand-off is its output.

    Args:
        client: Provider client; called through `generate`, once per turn unless the call is retried.
        messages: Conversation messages. The list is copied, never mutated.
        tools: Tool definitions in the provider's format; None for a run without tools.
        registry: Registry that executes the tool calls.
        system_prompt: Optional system prompt.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        max_iterations: Maximum turns before the hand-off call.
        before_tool_call: Optional hook run before each tool call. A returned string rejects the
            call. If the hook raises, the call is not executed either.
        retry_policy: How transient errors are retried; `RetryPolicy.from_settings()` by default.

    Returns:
        The run's outcome and output. The last response is not appended to the history.
    """
    policy = retry_policy or RetryPolicy.from_settings()
    conversation = list(messages)
    parts: list[str] = []  # the text of the truncated turns since the last tool round
    truncations = 0
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        logger.debug("Tool iteration %d/%d", iteration, max_iterations)

        # Generate response
        try:
            response = await generate_with_retry(
                client,
                conversation,
                policy=policy,
                system_prompt=system_prompt,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except ProviderError as exc:
            return _llm_error(exc, parts, conversation)

        if response.stop_reason == StopReason.MAX_TOKENS:
            truncations += 1
            logger.warning("Response cut off at max_tokens (%d in a row)", truncations)
            if truncations > MAX_CONTINUATIONS:
                text = "".join(parts) + response.content
                return LoopResult(response, text, conversation, RunOutcome.FAILED, FailureReason.OUTPUT_LIMIT)

            # Another turn: the model reissues the cut-off tool calls, which are skipped, or continues its text.
            if not response.has_tool_calls:
                parts.append(response.content)
            conversation.extend(_continuation(response))
            continue

        # If no tool calls, we're done
        if not response.has_tool_calls:
            return LoopResult(response, "".join(parts) + response.content, conversation, RunOutcome.SUCCEEDED)

        truncations = 0
        parts.clear()

        # Add assistant message with tool calls
        conversation.append(LLMMessage.assistant(response.content, response.tool_calls))

        # Execute each tool and collect results
        for tool_call in response.tool_calls:
            try:
                reason = await before_tool_call(tool_call) if before_tool_call else None
                if reason is None:
                    logger.info("Executing tool: %s", tool_call.name)
                    result = await registry.execute(tool_call.name, tool_call.arguments)
                    tool_output = result.to_model_content()  # capped to the tool output limits
                    is_error = result.is_error
                else:
                    logger.warning("Rejected tool call %s: %s", tool_call.name, reason)
                    tool_output = cap_head(f"Error: {reason}", name="error")
                    is_error = True
            except Exception as e:
                logger.exception("Tool execution failed: %s", tool_call.name)
                tool_output = cap_head(f"Error executing tool: {e}", name="error")
                is_error = True

            # Add tool result to conversation
            conversation.append(
                LLMMessage.tool_result(
                    tool_call_id=tool_call.id,
                    content=tool_output,
                    name=tool_call.name,
                    is_error=is_error,
                )
            )

    # Step limit reached: one more call, for a hand-off summary. It keeps the tool definitions,
    # which a history with tool calls needs, but no tool may be called.
    logger.warning("Step limit reached after %d turns; asking for a hand-off summary", max_iterations)
    conversation.append(LLMMessage.user(STEP_LIMIT_PROMPT))
    try:
        final_response = await generate_with_retry(
            client,
            conversation,
            policy=policy,
            system_prompt=system_prompt,
            tools=tools,
            tool_choice=ToolChoice.NONE,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except ProviderError as exc:
        return _llm_error(exc, parts, conversation)
    return _step_limit(final_response, conversation)


def _llm_error(error: ProviderError, parts: list[str], history: list[LLMMessage]) -> LoopResult:
    """Fail the run on the error that ended an LLM call."""
    logger.error("LLM call failed: %s", error, exc_info=error)
    return LoopResult(
        None,
        "".join(parts),
        history,
        RunOutcome.FAILED,
        FailureReason.LLM_ERROR,
        detail=str(error),
        error_class=error.error_class,
        attempts=error.attempts,
    )


def _step_limit(response: LLMResponse, history: list[LLMMessage]) -> LoopResult:
    """Fail the run at the step limit, with the hand-off turn as its output; its tool calls are not run.

    The hand-off answers STEP_LIMIT_PROMPT, so the text of truncated turns before it is not output.
    """
    if response.has_tool_calls:  # a provider with no tool choice none (Ollama), or one that ignores it
        logger.warning("Not running %d tool call(s) from the step-limit hand-off turn", len(response.tool_calls))
        response = replace(response, tool_calls=[])
    return LoopResult(response, response.content, history, RunOutcome.FAILED, FailureReason.STEP_LIMIT)


def _continuation(response: LLMResponse) -> list[LLMMessage]:
    """The messages that follow a reply cut off at max_tokens.

    Each of the reply's tool calls gets a request to reissue it, in place of a result. A reply without
    tool calls gets a request to continue. An empty reply adds no assistant message: the Anthropic API
    rejects one with a 400.
    """
    if response.has_tool_calls:
        reissues = [
            LLMMessage.tool_result(call.id, REISSUE_TOOL_CALL, call.name, is_error=True) for call in response.tool_calls
        ]
        return [LLMMessage.assistant(response.content, response.tool_calls), *reissues]
    if not response.content:
        return [LLMMessage.user(CONTINUE_PROMPT)]
    return [LLMMessage.assistant(response.content), LLMMessage.user(CONTINUE_PROMPT)]
