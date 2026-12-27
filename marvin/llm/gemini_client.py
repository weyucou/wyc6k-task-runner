# Copyright (c) 2026 MNKT
"""Google Gemini LLM client with tool support."""

import os
from http import HTTPStatus
from typing import Any

import httpx2
from google import genai
from google.genai import errors

from marvin.llm.base import (
    BaseLLMClient,
    LLMMessage,
    LLMResponse,
    MessageRole,
    StopReason,
    ToolCall,
    ToolChoice,
)
from marvin.llm.retry import ErrorClass, ProviderError, parse_retry_after

_DEFAULT_MODEL = "gemini-3.6-flash"


def _error_details(body: Any) -> list[dict[str, Any]]:
    """The details of an error body: `QuotaFailure` names the quotas, `RetryInfo` holds the delay."""
    try:
        return body["error"]["details"]
    except KeyError, TypeError:  # none, or a body that did not come from the API
        return []


class GeminiClient(BaseLLMClient):
    """Google Gemini client with function calling support."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Gemini client."""
        default_model = os.getenv("DEFAULT_GEMINI_MODEL", _DEFAULT_MODEL)
        super().__init__(api_key, base_url, model or default_model, **kwargs)
        self._client: Any = None

    def _get_client(self) -> Any:
        """Get or create the Gemini client."""
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _convert_messages(self, messages: list[LLMMessage]) -> list[dict[str, Any]]:
        """Convert messages to Gemini's format."""
        result = []

        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                # System messages handled separately
                continue

            if msg.role == MessageRole.TOOL:
                # Tool results use function_response; Gemini reads an "error" key as a failed call
                response_key = "error" if msg.is_error else "result"
                result.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "function_response": {
                                    "name": msg.name or "unknown",
                                    "response": {response_key: msg.content},
                                }
                            }
                        ],
                    }
                )
            elif msg.role == MessageRole.ASSISTANT and msg.tool_calls:
                # Assistant with function calls
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append(
                        {
                            "function_call": {
                                "name": tc.name,
                                "args": tc.arguments,
                            }
                        }
                    )
                result.append({"role": "model", "parts": parts})
            elif msg.role == MessageRole.ASSISTANT:
                result.append(
                    {
                        "role": "model",
                        "parts": [{"text": msg.content}],
                    }
                )
            else:
                result.append(
                    {
                        "role": "user",
                        "parts": [{"text": msg.content}],
                    }
                )

        return result

    def _convert_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert tool definitions to Gemini format."""
        gemini_functions = []

        for tool in tools:
            # Handle both Anthropic and OpenAI formats
            if "function" in tool:
                # OpenAI format
                func = tool["function"]
                gemini_functions.append(
                    {
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "parameters": func.get("parameters", {}),
                    }
                )
            else:
                # Anthropic format or direct format
                gemini_functions.append(
                    {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("input_schema", tool.get("parameters", {})),
                    }
                )

        return [{"function_declarations": gemini_functions}]

    def _parse_response(self, response: Any) -> LLMResponse:
        """Parse Gemini response into LLMResponse."""
        content_parts = []
        tool_calls = []
        tool_call_counter = 0
        finish_reason = None

        # Extract parts from response
        if hasattr(response, "candidates") and response.candidates:
            candidate = response.candidates[0]
            finish_reason = getattr(candidate, "finish_reason", None)
            if hasattr(candidate, "content") and candidate.content:
                for part in candidate.content.parts:
                    if hasattr(part, "text") and part.text:
                        content_parts.append(part.text)
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        tool_calls.append(
                            ToolCall(
                                id=f"call_{tool_call_counter}",
                                name=fc.name,
                                arguments=dict(fc.args) if fc.args else {},
                            )
                        )
                        tool_call_counter += 1

        # Determine stop reason. The output limit comes first: a cut-off reply's tool calls may be incomplete.
        stop_reason = StopReason.END_TURN
        if finish_reason and "MAX" in str(finish_reason):
            stop_reason = StopReason.MAX_TOKENS
        elif tool_calls:
            stop_reason = StopReason.TOOL_USE

        # Token usage
        input_tokens = 0
        output_tokens = 0
        if hasattr(response, "usage_metadata"):
            input_tokens = getattr(response.usage_metadata, "prompt_token_count", 0)
            output_tokens = getattr(response.usage_metadata, "candidates_token_count", 0)

        return LLMResponse(
            content="\n".join(content_parts),
            stop_reason=stop_reason,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self.model or _DEFAULT_MODEL,
        )

    def _to_provider_error(self, exc: Exception) -> ProviderError:
        """Classify an exception from an API call."""
        if isinstance(exc, httpx2.TransportError):
            return ProviderError(repr(exc), ErrorClass.TRANSIENT)
        if not isinstance(exc, errors.APIError):
            return ProviderError(repr(exc), ErrorClass.FATAL)

        message = exc.message or str(exc)
        headers = getattr(exc.response, "headers", {})
        if exc.code != HTTPStatus.TOO_MANY_REQUESTS:
            return ProviderError.from_response(exc.code, message, headers)

        # A 429's message says "quota" for a per-minute limit too. Only the ID of the quota tells them apart.
        details = _error_details(exc.details)
        quota_ids = [violation.get("quotaId", "") for detail in details for violation in detail.get("violations", [])]
        daily = any("PerDay" in quota_id or "Daily" in quota_id for quota_id in quota_ids)
        retry_delay = next((detail["retryDelay"] for detail in details if "retryDelay" in detail), "")  # e.g. "38s"
        if retry_delay:
            headers = {"retry-after": retry_delay.removesuffix("s")}
        return ProviderError(
            message,
            ErrorClass.QUOTA if daily else ErrorClass.TRANSIENT,
            status_code=exc.code,
            retry_after=parse_retry_after(headers),
        )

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
        """Generate a response from Gemini."""
        client = self._get_client()

        # Build config
        config: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        if system_prompt:
            config["system_instruction"] = system_prompt

        if stop_sequences:
            config["stop_sequences"] = stop_sequences

        if tools:
            config["tools"] = self._convert_tools(tools)
            if tool_choice == ToolChoice.NONE:  # the function calling mode defaults to auto
                config["tool_config"] = {"function_calling_config": {"mode": "NONE"}}

        # Convert messages
        contents = self._convert_messages(messages)

        # Build request kwargs
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "contents": contents,
            "config": config,
        }

        try:
            response = await client.aio.models.generate_content(**request_kwargs)
            return self._parse_response(response)
        except ImportError:
            raise
        except Exception as e:
            raise self._to_provider_error(e) from e
