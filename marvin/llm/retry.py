# Copyright (c) 2026 MNKT
"""Provider error classes, and the retry policy shared by every provider client.

A client raises a failed API call as a `ProviderError`. `generate_with_retry` wraps the client's
single-call `generate` and retries the transient ones. The SDKs' own retries are off, so attempts
are not multiplied.
"""

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from enum import StrEnum
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from marvin import settings
from marvin.llm.base import BaseLLMClient, LLMMessage, LLMResponse

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

logger = logging.getLogger(__name__)

# With every 5xx.
_TRANSIENT_STATUSES = (HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.CONFLICT, HTTPStatus.TOO_MANY_REQUESTS)
# Anthropic reports a used-up credit balance, and a spend limit that the customer set, as a 400.
_QUOTA_STATUSES = (HTTPStatus.BAD_REQUEST, HTTPStatus.TOO_MANY_REQUESTS)

_CONTEXT_OVERFLOW = re.compile(
    r"prompt is too long"  # Anthropic
    r"|context_length_exceeded"  # OpenAI
    r"|maximum context length"  # vLLM
    r"|input token count.*exceeds"  # Gemini
    r"|longer than the context length",  # Ollama
    re.IGNORECASE,
)
# `billing` in a URL path does not count: OpenAI's ordinary rate-limit message ends with a link to /account/billing.
_QUOTA = re.compile(
    r"insufficient_quota|exceeded your current quota|(?<!/)billing|credit balance|spend[ _]limit|usage limit",
    re.IGNORECASE,
)


class ErrorClass(StrEnum):
    """What a failed API call means for the run."""

    TRANSIENT = "transient"  # overload, rate limit or dropped connection: the only class that is retried
    QUOTA = "quota"  # quota, credit or spend limit used up: a retry cannot succeed
    CONTEXT_OVERFLOW = "context_overflow"  # the conversation does not fit the model's context window
    FATAL = "fatal"  # auth, an invalid request, or a bug: the same call fails again


class ProviderError(Exception):
    """A failed API call, as a provider client raises it.

    `retry_after` is the delay the server asked for, in seconds. `attempts` counts the calls made.
    """

    def __init__(
        self,
        message: str,
        error_class: ErrorClass,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.status_code = status_code
        self.retry_after = retry_after
        self.attempts = 1

    def __str__(self) -> str:
        attempts = f"{self.attempts} attempt{'' if self.attempts == 1 else 's'}"
        return f"{self.error_class}: {super().__str__()} (after {attempts})"

    @classmethod
    def from_response(
        cls, status_code: int, message: str, headers: Mapping[str, str], *, code: str | None = None
    ) -> ProviderError:
        """Classify an HTTP error response. `code` is the provider's own error code, when it sends one."""
        if code:
            message = f"{message} ({code})"
        error_class = classify_status(status_code, message)
        # The server's own verdict, which the SDKs' retries follow too. A used-up quota or an overflow stays one.
        should_retry = headers.get("x-should-retry")
        if error_class == ErrorClass.TRANSIENT and should_retry == "false":
            error_class = ErrorClass.FATAL
        elif error_class == ErrorClass.FATAL and should_retry == "true":
            error_class = ErrorClass.TRANSIENT
        return cls(message, error_class, status_code=status_code, retry_after=parse_retry_after(headers))


def classify_status(status_code: int, message: str) -> ErrorClass:
    """Classify an HTTP error status and its message."""
    if status_code == HTTPStatus.CONTENT_TOO_LARGE or _CONTEXT_OVERFLOW.search(message):
        return ErrorClass.CONTEXT_OVERFLOW
    if status_code == HTTPStatus.PAYMENT_REQUIRED or (status_code in _QUOTA_STATUSES and _QUOTA.search(message)):
        return ErrorClass.QUOTA
    if status_code in _TRANSIENT_STATUSES or status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
        return ErrorClass.TRANSIENT
    return ErrorClass.FATAL


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """The delay the server asks for, in seconds: `retry-after-ms`, else `retry-after` as seconds or an HTTP-date.

    None when no header holds a delay, or it is negative (a date in the past).
    """
    retry_after = headers.get("retry-after", "")
    if (milliseconds := _to_float(headers.get("retry-after-ms", ""))) is not None:
        delay = milliseconds / 1000
    elif (seconds := _to_float(retry_after)) is not None:
        delay = seconds
    else:
        delay = _seconds_until(retry_after)
    return delay if delay is not None and delay >= 0 else None


def _to_float(value: str) -> float | None:
    """`value` as a finite number, else None."""
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _seconds_until(http_date: str) -> float | None:
    """The seconds from now until `http_date`, else None when it is not a date."""
    try:
        return parsedate_to_datetime(http_date).timestamp() - time.time()
    except ValueError, OverflowError:
        return None


@dataclass(frozen=True)
class RetryPolicy:
    """How often, and after what delay in seconds, a transient error is retried."""

    max_retries: int
    base_delay: float  # doubles with each retry
    max_delay: float
    max_retry_after: float  # the longest server-requested delay to wait for
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep

    @classmethod
    def from_settings(cls) -> RetryPolicy:
        """The policy set by the `LLM_*` environment variables."""
        return cls(
            max_retries=settings.LLM_MAX_RETRIES,
            base_delay=settings.LLM_RETRY_BASE_DELAY_SECONDS,
            max_delay=settings.LLM_RETRY_MAX_DELAY_SECONDS,
            max_retry_after=settings.LLM_RETRY_AFTER_MAX_SECONDS,
        )


async def generate_with_retry(
    client: BaseLLMClient, messages: list[LLMMessage], *, policy: RetryPolicy, **kwargs: Any
) -> LLMResponse:
    """Call `client.generate(messages, **kwargs)`, and retry it on a transient error.

    The delay is the server's `retry_after`, else a backoff that doubles from `policy.base_delay` up to
    `policy.max_delay`.

    Raises:
        ProviderError: The last error, with `attempts` set: one of any other class, a transient one once the
            retries are used up, or one whose `retry_after` is over `policy.max_retry_after`.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return await client.generate(messages, **kwargs)
        except ProviderError as exc:
            exc.attempts = attempt
            if exc.error_class != ErrorClass.TRANSIENT or attempt > policy.max_retries:
                raise
            if exc.retry_after is not None and exc.retry_after > policy.max_retry_after:
                logger.warning(
                    "LLM call not retried: the server asks for a %.1fs delay, over the %.1fs cap",
                    exc.retry_after,
                    policy.max_retry_after,
                )
                raise
            # A retry_after of 0 falls back to the backoff: retrying at once would use up the attempts.
            delay = exc.retry_after or min(policy.base_delay * 2 ** (attempt - 1), policy.max_delay)
            logger.warning(
                "LLM call failed: class=%s attempt=%d/%d retry_in=%.1fs status=%s",
                exc.error_class,
                attempt,
                policy.max_retries + 1,
                delay,
                exc.status_code,
            )
        await policy.sleep(delay)
