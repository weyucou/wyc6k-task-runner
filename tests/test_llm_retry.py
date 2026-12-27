# Copyright (c) 2026 MNKT
"""Tests for provider error classification and the shared retry policy. No test sleeps."""

import datetime as dt
import logging
from email.utils import format_datetime

import pytest

from marvin import settings
from marvin.llm.base import LLMMessage
from marvin.llm.retry import (
    ErrorClass,
    ProviderError,
    RetryPolicy,
    classify_status,
    generate_with_retry,
    parse_retry_after,
)
from tests.fake_llm import FakeLLMClient, fake_provider_error, fake_retry_policy, fake_text

MESSAGES = [LLMMessage.user("What is 2 + 2?")]


class TestClassifyStatus:
    @pytest.mark.parametrize("status_code", [408, 409, 429, 500, 503, 529])
    def test_transient_statuses(self, status_code: int) -> None:
        assert classify_status(status_code, "Overloaded") is ErrorClass.TRANSIENT

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
    def test_fatal_statuses(self, status_code: int) -> None:
        assert classify_status(status_code, "invalid request") is ErrorClass.FATAL

    @pytest.mark.parametrize(
        ("status_code", "message"),
        [
            pytest.param(429, "You exceeded your current quota, please check your plan.", id="openai-quota"),
            pytest.param(429, "Rate limited (insufficient_quota)", id="openai-code"),
            pytest.param(429, "Your account is not active, please check your billing details.", id="openai-inactive"),
            pytest.param(429, "You have reached your API usage limits: ...", id="anthropic-tier-cap"),
            pytest.param(429, "Rate limited (enforced_spend_limit_reached)", id="anthropic-code"),
            pytest.param(429, "The workspace's spend limit is used up.", id="spend-limit"),
            pytest.param(400, "You have reached your specified API usage limits.", id="anthropic-own-limit"),
            pytest.param(400, "Your credit balance is too low to access the Anthropic API.", id="anthropic-credits"),
            pytest.param(402, "Payment required", id="payment-required"),
        ],
    )
    def test_exhausted_quota(self, status_code: int, message: str) -> None:
        assert classify_status(status_code, message) is ErrorClass.QUOTA

    @pytest.mark.parametrize(
        ("status_code", "message"),
        [
            pytest.param(413, "Request exceeds the maximum allowed number of bytes", id="too-large"),
            pytest.param(400, "prompt is too long: 215000 tokens > 200000 maximum", id="anthropic"),
            pytest.param(400, "Your input exceeds the context window. (context_length_exceeded)", id="openai-code"),
            pytest.param(400, "This model's maximum context length is 8192 tokens.", id="vllm"),
            pytest.param(400, "The input token count (1200000) exceeds the maximum number of tokens", id="gemini"),
            pytest.param(400, "the prompt is longer than the context length currently available", id="ollama"),
        ],
    )
    def test_context_overflow(self, status_code: int, message: str) -> None:
        assert classify_status(status_code, message) is ErrorClass.CONTEXT_OVERFLOW

    @pytest.mark.parametrize(
        ("status_code", "message"),
        [
            # OpenAI ends an ordinary rate-limit message with this link.
            pytest.param(
                429,
                "Rate limit reached. You can increase your rate limit by adding a payment method to your account at "
                "https://platform.openai.com/account/billing. (rate_limit_exceeded)",
                id="billing-link",
            ),
            pytest.param(503, "The billing service is unavailable.", id="server-error"),
        ],
    )
    def test_quota_wording_in_a_transient_error(self, status_code: int, message: str) -> None:
        assert classify_status(status_code, message) is ErrorClass.TRANSIENT


class TestParseRetryAfter:
    @pytest.mark.parametrize(
        ("headers", "seconds"),
        [
            pytest.param({"retry-after-ms": "1500"}, 1.5, id="milliseconds"),
            pytest.param({"retry-after": "7"}, 7, id="seconds"),
            pytest.param({"retry-after-ms": "1500", "retry-after": "7"}, 1.5, id="milliseconds-win"),
            pytest.param({"retry-after-ms": "soon", "retry-after": "7"}, 7, id="unparseable-milliseconds"),
            pytest.param({"retry-after": "soon"}, None, id="unparseable"),
            pytest.param({"retry-after": "-5"}, None, id="negative"),
            pytest.param({"retry-after": "nan"}, None, id="nan"),
            pytest.param({"retry-after": "inf"}, None, id="infinite"),
            pytest.param({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, None, id="past-date"),
            pytest.param({"retry-after": "Wed, 21 Oct 99999999999 07:28:00 GMT"}, None, id="overflowing-date"),
            pytest.param({}, None, id="no-header"),
        ],
    )
    def test_delay_in_seconds(self, headers: dict[str, str], seconds: float | None) -> None:
        assert parse_retry_after(headers) == seconds

    def test_http_date(self) -> None:
        date = dt.datetime.now(tz=dt.UTC) + dt.timedelta(seconds=30)

        assert parse_retry_after({"retry-after": format_datetime(date, usegmt=True)}) == pytest.approx(30, abs=5)


class TestProviderError:
    def test_from_response(self) -> None:
        error = ProviderError.from_response(529, "Overloaded", {"retry-after": "7"})

        assert (error.error_class, error.status_code, error.retry_after, error.attempts) == (
            ErrorClass.TRANSIENT,
            529,
            7,
            1,
        )

    def test_the_provider_code_is_classified_and_reported(self) -> None:
        error = ProviderError.from_response(429, "Too many requests", {}, code="insufficient_quota")

        assert error.error_class is ErrorClass.QUOTA
        assert str(error) == "quota: Too many requests (insufficient_quota) (after 1 attempt)"

    def test_str_names_the_class_and_the_attempts(self) -> None:
        error = ProviderError("Overloaded", ErrorClass.TRANSIENT)
        error.attempts = 5

        assert str(error) == "transient: Overloaded (after 5 attempts)"

    @pytest.mark.parametrize(
        ("status_code", "message", "should_retry", "error_class"),
        [
            pytest.param(500, "Internal server error", "false", ErrorClass.FATAL, id="do-not-retry"),
            pytest.param(400, "Try again", "true", ErrorClass.TRANSIENT, id="retry"),
            pytest.param(429, "insufficient_quota", "true", ErrorClass.QUOTA, id="quota-kept"),
            pytest.param(400, "prompt is too long", "true", ErrorClass.CONTEXT_OVERFLOW, id="overflow-kept"),
        ],
    )
    def test_x_should_retry_overrides_the_status(
        self, status_code: int, message: str, should_retry: str, error_class: ErrorClass
    ) -> None:
        error = ProviderError.from_response(status_code, message, {"x-should-retry": should_retry})

        assert error.error_class is error_class


class TestRetryPolicy:
    def test_from_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "LLM_MAX_RETRIES", 1)
        monkeypatch.setattr(settings, "LLM_RETRY_BASE_DELAY_SECONDS", 0.5)
        monkeypatch.setattr(settings, "LLM_RETRY_MAX_DELAY_SECONDS", 3)
        monkeypatch.setattr(settings, "LLM_RETRY_AFTER_MAX_SECONDS", 20)

        assert RetryPolicy.from_settings() == RetryPolicy(
            max_retries=1, base_delay=0.5, max_delay=3, max_retry_after=20
        )


class TestGenerateWithRetry:
    @pytest.mark.asyncio
    async def test_transient_errors_are_retried(self) -> None:
        answer = fake_text("4")
        client = FakeLLMClient(
            [fake_provider_error(ErrorClass.TRANSIENT), fake_provider_error(ErrorClass.TRANSIENT), answer]
        )
        policy, delays = fake_retry_policy()

        response = await generate_with_retry(
            client, MESSAGES, policy=policy, system_prompt="Be brief.", tools=[{"name": "t"}], max_tokens=256
        )

        assert response is answer
        assert delays == [2, 4]
        first, *retries = client.requests
        assert (first.messages, first.system_prompt, first.tools, first.max_tokens) == (
            MESSAGES,
            "Be brief.",
            [{"name": "t"}],
            256,
        )
        assert retries == [first, first]

    @pytest.mark.asyncio
    async def test_exhausted_retries_raise_the_last_error(self) -> None:
        last = fake_provider_error(ErrorClass.TRANSIENT, status=503)
        client = FakeLLMClient([*(fake_provider_error(ErrorClass.TRANSIENT, status=529) for _ in range(4)), last])
        policy, delays = fake_retry_policy(max_retries=4)

        with pytest.raises(ProviderError) as raised:
            await generate_with_retry(client, MESSAGES, policy=policy)

        assert raised.value is last
        assert (last.error_class, last.attempts) == (ErrorClass.TRANSIENT, 5)
        assert len(client.requests) == 5
        assert delays == [2, 4, 8, 10]  # doubles up to max_delay

    @pytest.mark.parametrize("error_class", [ErrorClass.QUOTA, ErrorClass.CONTEXT_OVERFLOW, ErrorClass.FATAL])
    @pytest.mark.asyncio
    async def test_other_classes_fail_at_once(self, error_class: ErrorClass) -> None:
        client = FakeLLMClient([fake_provider_error(error_class, retry_after=5)])
        policy, delays = fake_retry_policy()

        with pytest.raises(ProviderError) as raised:
            await generate_with_retry(client, MESSAGES, policy=policy)

        assert (raised.value.error_class, raised.value.attempts) == (error_class, 1)
        assert (len(client.requests), delays) == (1, [])

    @pytest.mark.parametrize(
        ("retry_after", "delay"),
        [
            pytest.param(5, 5, id="honoured"),
            pytest.param(60, 60, id="at-the-cap"),
            # Retrying at once would use up the attempts, so 0 counts as no delay given.
            pytest.param(0, 2, id="zero"),
        ],
    )
    @pytest.mark.asyncio
    async def test_retry_after_replaces_the_backoff(self, retry_after: float, delay: float) -> None:
        client = FakeLLMClient([fake_provider_error(ErrorClass.TRANSIENT, retry_after=retry_after), fake_text("4")])
        policy, delays = fake_retry_policy()

        await generate_with_retry(client, MESSAGES, policy=policy)

        assert delays == [delay]

    @pytest.mark.asyncio
    async def test_retry_after_over_the_cap_fails_without_sleeping(self, caplog: pytest.LogCaptureFixture) -> None:
        client = FakeLLMClient([fake_provider_error(ErrorClass.TRANSIENT, status=429, retry_after=120)])
        policy, delays = fake_retry_policy()

        with (
            caplog.at_level(logging.WARNING, logger="marvin.llm.retry"),
            pytest.raises(ProviderError, match=r"^transient: scripted error \(after 1 attempt\)$"),
        ):
            await generate_with_retry(client, MESSAGES, policy=policy)

        assert (len(client.requests), delays) == (1, [])
        assert [record.getMessage() for record in caplog.records] == [
            "LLM call not retried: the server asks for a 120.0s delay, over the 60.0s cap"
        ]

    @pytest.mark.asyncio
    async def test_each_retry_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        client = FakeLLMClient(
            [
                fake_provider_error(ErrorClass.TRANSIENT, status=529),
                fake_provider_error(ErrorClass.TRANSIENT, status=429, retry_after=7),
                fake_text("4"),
            ]
        )
        policy, _ = fake_retry_policy()

        with caplog.at_level(logging.WARNING, logger="marvin.llm.retry"):
            await generate_with_retry(client, MESSAGES, policy=policy)

        assert [(record.levelname, record.getMessage()) for record in caplog.records] == [
            ("WARNING", "LLM call failed: class=transient attempt=1/5 retry_in=2.0s status=529"),
            ("WARNING", "LLM call failed: class=transient attempt=2/5 retry_in=7.0s status=429"),
        ]
