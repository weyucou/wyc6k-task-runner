# Copyright (c) 2026 MNKT
"""Tests for entrypoint.py — one-shot Fargate runner."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

import entrypoint
from marvin.context import CustomerContextBundle, MemoryEntry
from marvin.llm.base import LLMMessage, LLMResponse, ToolChoice
from marvin.llm.retry import ErrorClass
from marvin.loop import MAX_CONTINUATIONS, FailureReason, LoopResult, RunOutcome, run_tool_loop
from marvin.models import TaskEnvelope
from marvin.tools import ToolRegistry
from marvin.workspace import Workspace, WorkspaceError
from tests.fake_llm import (
    FakeLLMClient,
    fake_max_tokens,
    fake_provider_error,
    fake_text,
    fake_tool_call,
    fake_tool_calls,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

PRE_CONTRACT_ENVELOPE_JSON = (Path(__file__).parent / "fixtures" / "envelopes" / "pre_contract_sender.json").read_text(
    encoding="utf-8"
)

WORK_BRANCH = "feature/42-export-invoices"

LEAK_MARKER = "sk-ant-LEAKMARKER"
# agent.api_key is rejected at parse. It ends the JSON, where pydantic's truncated input_value would show it.
LEAKY_ENVELOPE_JSON = json.dumps(
    {
        "schema_version": 1,
        "task_id": "task-001",
        "customer_id": "cust-001",
        "task_source_id": 12,
        "repository": "acme-corp/billing-api",
        "issue_url": "https://github.com/acme-corp/billing-api/issues/42",
        "action": "develop",
        "context_s3_prefix": "s3://bucket/customers/cust-001/projects/billing-api/",
        "agent": {
            "provider": "anthropic",
            "model_name": "claude-sonnet-5-5",
            "tool_profile": "coding",
            "api_key": LEAK_MARKER,
        },
    }
)


def _make_envelope_dict(**kwargs) -> dict:
    defaults = {
        "schema_version": 1,
        "task_id": "task-001",
        "customer_id": "cust-001",
        "task_source_id": 12,
        "repository": "acme-corp/billing-api",
        "issue_url": "https://github.com/acme-corp/billing-api/issues/42",
        "action": "develop",
        "agent": {
            "provider": "anthropic",
            "model_name": "claude-sonnet-5-5",
            "tool_profile": "coding",
        },
        "context_s3_prefix": "s3://bucket/customers/cust-001/projects/billing-api/",
        "user_message": "Hello, agent!",
    }
    defaults.update(kwargs)
    return defaults


def _log_lines(capsys: pytest.CaptureFixture[str]) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _make_context_bundle() -> CustomerContextBundle:
    return CustomerContextBundle(
        customer_id="cust-001",
        claude_md="# CLAUDE.md",
        sops={},
        project_goals="# Goals",
        memory_index="",
        daily_memories=[],
    )


def _succeeded(text: str = "reply") -> LoopResult:
    """The result of a run whose answer is `text`."""
    return LoopResult(fake_text(text), text, [], RunOutcome.SUCCEEDED)


def _run_loop(*replies: LLMResponse | Exception, max_iterations: int = 10) -> LoopResult:
    """Run the tool loop on scripted replies, for the result `AgentRunner.chat` would return."""
    client = FakeLLMClient(list(replies))
    messages = [LLMMessage.user("Do the task.")]
    return asyncio.run(run_tool_loop(client, messages, None, ToolRegistry(), max_iterations=max_iterations))


# The scripted replies, and the max_iterations, that end a run with each FailureReason.
FAILED_RUNS = [
    pytest.param([fake_provider_error(ErrorClass.FATAL)], 10, FailureReason.LLM_ERROR, id="llm_error"),
    pytest.param([fake_text("Half done.")], 0, FailureReason.STEP_LIMIT, id="step_limit"),
    pytest.param(
        [fake_max_tokens("Part. ")] * (MAX_CONTINUATIONS + 1), 10, FailureReason.OUTPUT_LIMIT, id="output_limit"
    ),
]


@pytest.fixture(autouse=True)
def workspace_clone(tmp_path, monkeypatch) -> Iterator[MagicMock]:
    """Stand in for the clone step, so the agent runs in tmp_path (tests/test_workspace.py covers the clone).

    The cwd that main() moves into the clone is restored at teardown.
    """
    monkeypatch.chdir(Path.cwd())
    workspace = Workspace(path=tmp_path, repository="acme-corp/billing-api", login="sandbox-bot")
    with patch("entrypoint.clone", return_value=workspace) as mock_clone:
        yield mock_clone


@pytest.fixture(autouse=True)
def workspace_branch(workspace_clone) -> Iterator[MagicMock]:
    """Stand in for the branch step, which leaves the clone on WORK_BRANCH (tests/test_workspace.py covers it)."""
    workspace = replace(workspace_clone.return_value, branch=WORK_BRANCH, default_branch="main")
    with patch("entrypoint.checkout_branch", return_value=workspace) as mock_checkout:
        yield mock_checkout


class TestMainExitCodes:
    def test_missing_env_var_returns_2(self, monkeypatch) -> None:
        monkeypatch.delenv("TASK_ENVELOPE_JSON", raising=False)
        assert entrypoint.main() == 2

    def test_malformed_json_returns_2(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", "not-valid-json{{{")
        assert entrypoint.main() == 2

    def test_invalid_envelope_schema_returns_2(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps({"task_id": "x"}))
        assert entrypoint.main() == 2

    @pytest.mark.parametrize(
        ("raw", "named"),
        [(LEAKY_ENVELOPE_JSON, "agent.api_key"), (LEAKY_ENVELOPE_JSON[:-1], "json_invalid")],
        ids=["api-key-rejected", "truncated-json"],
    )
    def test_invalid_envelope_logged_without_input(self, monkeypatch, capsys, raw, named) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", raw)
        assert entrypoint.main() == 2
        out, err = capsys.readouterr()
        assert LEAK_MARKER not in out + err
        assert named in out

    def test_pre_contract_envelope_returns_2_naming_the_fields(self, monkeypatch, capsys) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", PRE_CONTRACT_ENVELOPE_JSON)
        assert entrypoint.main() == 2
        [failure] = [line for line in _log_lines(capsys) if line["event"] == "Failed to parse task envelope"]
        locs = {tuple(error["loc"]) for error in failure["errors"]}
        assert locs == {
            ("schema_version",),
            ("task_id",),
            ("customer_id",),
            ("task_source_id",),
            ("repository",),
            ("agent",),
        }

    def test_credential_resolve_failure_returns_2(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        with patch("entrypoint.CredentialResolver") as mock_resolver_cls:
            mock_resolver_cls.return_value.resolve.side_effect = RuntimeError("Secret fetch failed")
            assert entrypoint.main() == 2

    def test_context_pull_failure_returns_2(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
        ):
            mock_svc_cls.return_value.pull.side_effect = Exception("S3 unreachable")
            assert entrypoint.main() == 2

    @pytest.mark.parametrize("repository", ["acme-corp/..", "acme-corp/."])
    def test_dot_repository_name_returns_2_naming_the_field(
        self, monkeypatch, capsys, workspace_clone, repository
    ) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict(repository=repository)))
        assert entrypoint.main() == 2
        [failure] = [line for line in _log_lines(capsys) if line["event"] == "Failed to parse task envelope"]
        assert {tuple(error["loc"]) for error in failure["errors"]} == {("repository",)}
        workspace_clone.assert_not_called()

    def test_step_limit_above_bound_returns_2_naming_the_field(self, monkeypatch, capsys, workspace_clone) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict(max_tool_iterations=201)))
        assert entrypoint.main() == 2
        [failure] = [line for line in _log_lines(capsys) if line["event"] == "Failed to parse task envelope"]
        assert {tuple(error["loc"]) for error in failure["errors"]} == {("max_tool_iterations",)}
        workspace_clone.assert_not_called()

    def test_clone_failure_returns_2(self, monkeypatch, capsys, workspace_clone, workspace_branch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        workspace_clone.side_effect = WorkspaceError("git clone failed: repository not found")
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc_cls.return_value.pull.return_value = _make_context_bundle()
            assert entrypoint.main() == 2
        mock_runner_cls.assert_not_called()
        workspace_branch.assert_not_called()
        [failure] = [line for line in _log_lines(capsys) if line["event"] == "Failed to clone repository"]
        assert failure["step"] == "clone"
        assert failure["error"] == "git clone failed: repository not found"

    def test_branch_failure_returns_2(self, monkeypatch, capsys, workspace_branch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict(action="review")))
        error = "issue #42 has 0 open PRs that close it; a review needs exactly 1"
        workspace_branch.side_effect = WorkspaceError(error)
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc_cls.return_value.pull.return_value = _make_context_bundle()
            assert entrypoint.main() == 2
        mock_runner_cls.assert_not_called()
        [failure] = [line for line in _log_lines(capsys) if line["event"] == "Failed to check out the work branch"]
        assert failure["step"] == "branch"
        assert failure["error"] == error

    def test_agent_run_failure_returns_1(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc_cls.return_value.pull.return_value = _make_context_bundle()
            mock_runner_cls.return_value.chat = AsyncMock(side_effect=RuntimeError("LLM timeout"))
            assert entrypoint.main() == 1

    def test_success_returns_0(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc = mock_svc_cls.return_value
            mock_svc.pull.return_value = _make_context_bundle()
            mock_svc.push_memory.return_value = None
            mock_runner_cls.return_value.chat = AsyncMock(return_value=_succeeded("Agent reply"))
            assert entrypoint.main() == 0

    def test_memory_write_failure_still_returns_0(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc = mock_svc_cls.return_value
            mock_svc.pull.return_value = _make_context_bundle()
            mock_svc.push_memory.side_effect = Exception("S3 write failed")
            mock_runner_cls.return_value.chat = AsyncMock(return_value=_succeeded("Agent reply"))
            assert entrypoint.main() == 0


class TestMainContextBundle:
    def test_context_bundle_passed_to_runner(self, monkeypatch) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        bundle = _make_context_bundle()
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc = mock_svc_cls.return_value
            mock_svc.pull.return_value = bundle
            mock_svc.push_memory.return_value = None
            mock_runner_cls.return_value.chat = AsyncMock(return_value=_succeeded())
            entrypoint.main()
            _, kwargs = mock_runner_cls.call_args
            assert kwargs["context_bundle"] is bundle

    def test_memory_entry_written_with_task_id(self, monkeypatch) -> None:
        envelope_dict = _make_envelope_dict(task_id="task-abc")
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(envelope_dict))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc = mock_svc_cls.return_value
            mock_svc.pull.return_value = _make_context_bundle()
            mock_svc.push_memory.return_value = None
            mock_runner_cls.return_value.chat = AsyncMock(return_value=_succeeded("summary text"))
            entrypoint.main()
            assert mock_svc.push_memory.call_count == 1
            _, kwargs = mock_svc.push_memory.call_args
            entry: MemoryEntry = mock_svc.push_memory.call_args[0][1]
            assert "task-abc" in entry.content


class TestMainRunsTheTask:
    def _run(self, monkeypatch, envelope_dict: dict, api_key: str | None = None) -> tuple[MagicMock, MagicMock]:
        """Run main() to exit 0 with credentials, S3 and the runner patched.

        Returns the patched ContextBundleService instance and AgentRunner class.
        """
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(envelope_dict))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=api_key),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc_cls.return_value.pull.return_value = _make_context_bundle()
            mock_runner_cls.return_value.chat = AsyncMock(return_value=_succeeded())
            assert entrypoint.main() == 0
        return mock_svc_cls.return_value, mock_runner_cls

    def test_runner_built_from_agent_block_and_resolved_key(self, monkeypatch) -> None:
        envelope_dict = _make_envelope_dict()
        _, mock_runner_cls = self._run(monkeypatch, envelope_dict, api_key="sk-resolved")
        kwargs = mock_runner_cls.call_args.kwargs
        assert kwargs["agent"] == TaskEnvelope.model_validate(envelope_dict).agent_config("sk-resolved")
        assert kwargs["session_id"] == "task-001"

    def test_chat_receives_the_task_prompt(self, monkeypatch, tmp_path) -> None:
        envelope_dict = _make_envelope_dict()
        _, mock_runner_cls = self._run(monkeypatch, envelope_dict)
        prompt = mock_runner_cls.return_value.chat.call_args.args[0]
        envelope = TaskEnvelope.model_validate(envelope_dict)
        assert prompt == envelope.task_prompt(working_directory=str(tmp_path), work_branch=WORK_BRANCH)

    def test_context_read_and_memory_written_at_context_s3_prefix(self, monkeypatch) -> None:
        mock_svc, _ = self._run(monkeypatch, _make_envelope_dict())
        prefix = "s3://bucket/customers/cust-001/projects/billing-api/"
        mock_svc.pull.assert_called_once_with(prefix)
        assert mock_svc.push_memory.call_args.args[0] == prefix

    def test_task_fields_bound_to_log_context(self, monkeypatch, capsys) -> None:
        self._run(monkeypatch, _make_envelope_dict())
        [complete] = [line for line in _log_lines(capsys) if line["event"] == "Task complete"]
        assert complete["repository"] == "acme-corp/billing-api"
        assert complete["issue_url"] == "https://github.com/acme-corp/billing-api/issues/42"
        assert complete["action"] == "develop"
        assert complete["task_source_id"] == 12


class TestMainRunOutcome:
    def _run(self, monkeypatch, chat: dict, *, push_memory_error: Exception | None = None) -> tuple[int, MagicMock]:
        """Run main() with credentials, S3 and the runner patched; `chat` configures the runner's AsyncMock.

        Returns the exit code and the patched ContextBundleService instance.
        """
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
        ):
            mock_svc = mock_svc_cls.return_value
            mock_svc.pull.return_value = _make_context_bundle()
            mock_svc.push_memory.side_effect = push_memory_error
            mock_runner_cls.return_value.chat = AsyncMock(**chat)
            exit_code = entrypoint.main()
        return exit_code, mock_svc

    def test_succeeded_exits_0_and_writes_the_answer(self, monkeypatch, capsys) -> None:
        exit_code, mock_svc = self._run(monkeypatch, {"return_value": _run_loop(fake_text("Agent reply"))})

        assert exit_code == 0
        entry: MemoryEntry = mock_svc.push_memory.call_args.args[1]
        assert entry.content == "## task-001\n\nAgent reply\n"
        final = _log_lines(capsys)[-1]
        assert (final["event"], final["level"], final["exit_code"], final["outcome"], final["reason"]) == (
            "Task complete",
            "info",
            0,
            "succeeded",
            None,
        )

    @pytest.mark.parametrize(("replies", "max_iterations", "reason"), FAILED_RUNS)
    def test_failed_run_exits_1_and_writes_the_outcome(
        self, monkeypatch, capsys, replies, max_iterations, reason
    ) -> None:
        result = _run_loop(*replies, max_iterations=max_iterations)
        assert result.reason is reason

        exit_code, mock_svc = self._run(monkeypatch, {"return_value": result})

        assert exit_code == 1
        entry: MemoryEntry = mock_svc.push_memory.call_args.args[1]
        assert entry.content.startswith(f"## task-001\n\nOutcome: failed ({reason})\n")
        assert "scripted error" not in entry.content
        final = _log_lines(capsys)[-1]
        assert (final["event"], final["level"], final["exit_code"], final["outcome"], final["reason"]) == (
            "Task complete",
            "error",
            1,
            "failed",
            reason,
        )

    def test_llm_error_is_logged_with_its_class_and_kept_out_of_memory(self, monkeypatch, capsys) -> None:
        result = _run_loop(fake_provider_error(ErrorClass.QUOTA))

        exit_code, mock_svc = self._run(monkeypatch, {"return_value": result})

        assert exit_code == 1
        entry: MemoryEntry = mock_svc.push_memory.call_args.args[1]
        assert entry.content == "## task-001\n\nOutcome: failed (llm_error)\n"
        lines = {line["event"]: line for line in _log_lines(capsys)}
        failed = lines["Agent run failed"]
        assert (failed["level"], failed["outcome"], failed["reason"], failed["detail"]) == (
            "error",
            "failed",
            "llm_error",
            "quota: scripted error (after 1 attempt)",
        )
        assert (failed["error_class"], failed["attempts"]) == ("quota", 1)
        assert lines["Task complete"]["error_class"] == "quota"

    def test_partial_output_is_written_after_the_outcome(self, monkeypatch) -> None:
        result = _run_loop(fake_text("Half done."), max_iterations=0)

        exit_code, mock_svc = self._run(monkeypatch, {"return_value": result})

        assert exit_code == 1
        entry: MemoryEntry = mock_svc.push_memory.call_args.args[1]
        assert entry.content == "## task-001\n\nOutcome: failed (step_limit)\n\nPartial output:\n\nHalf done.\n"

    def test_memory_write_failure_on_a_failed_run_still_exits_1(self, monkeypatch) -> None:
        exit_code, _ = self._run(
            monkeypatch,
            {"return_value": _run_loop(fake_provider_error(ErrorClass.FATAL))},
            push_memory_error=Exception("S3 write failed"),
        )

        assert exit_code == 1

    def test_envelope_step_limit_ends_the_run_with_the_hand_off(self, monkeypatch) -> None:
        # The real AgentRunner and loop, on a scripted client: one call, then the hand-off turn.
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict(max_tool_iterations=1)))
        client = FakeLLMClient(
            [
                fake_tool_calls(fake_tool_call("memory_search", {"query": "issue 42"})),
                fake_text("Done: read the issue. Remaining: the fix. Workspace: clean."),
            ]
        )
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("marvin.runner.create_client_from_agent_config", return_value=client),
        ):
            mock_svc = mock_svc_cls.return_value
            mock_svc.pull.return_value = _make_context_bundle()
            exit_code = entrypoint.main()

        assert exit_code == 1
        assert [request.tool_choice for request in client.requests] == [ToolChoice.AUTO, ToolChoice.NONE]
        entry: MemoryEntry = mock_svc.push_memory.call_args.args[1]
        assert entry.content == (
            "## task-001\n\nOutcome: failed (step_limit)\n\n"
            "Partial output:\n\nDone: read the issue. Remaining: the fix. Workspace: clean.\n"
        )

    def test_raised_exception_logs_a_failed_outcome(self, monkeypatch, capsys) -> None:
        exit_code, mock_svc = self._run(monkeypatch, {"side_effect": RuntimeError("LLM timeout")})

        assert exit_code == 1
        mock_svc.push_memory.assert_not_called()
        final = _log_lines(capsys)[-1]
        assert (final["event"], final["level"], final["outcome"], final["reason"], final["error"]) == (
            "Agent run failed",
            "error",
            "failed",
            "exception",
            "LLM timeout",
        )


class TestBackgroundProcessCleanup:
    @pytest.mark.parametrize(
        ("chat", "exit_code"),
        [({"return_value": _succeeded()}, 0), ({"side_effect": RuntimeError("LLM timeout")}, 1)],
        ids=["run-succeeds", "run-raises"],
    )
    def test_processes_and_spill_dir_cleaned_up_when_the_run_ends(self, monkeypatch, chat, exit_code) -> None:
        monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(_make_envelope_dict()))
        run_end = MagicMock()
        with (
            patch("entrypoint.CredentialResolver.resolve", return_value=None),
            patch("entrypoint.ContextBundleService") as mock_svc_cls,
            patch("entrypoint.AgentRunner") as mock_runner_cls,
            patch("entrypoint.stop_background_processes", run_end.stop_background_processes),
            patch("entrypoint.cleanup_spill_dir", run_end.cleanup_spill_dir),
        ):
            mock_svc_cls.return_value.pull.return_value = _make_context_bundle()
            mock_runner_cls.return_value.chat = AsyncMock(**chat)
            assert entrypoint.main() == exit_code
        # The spill dir goes last: the process sessions' reader threads write into it.
        assert run_end.mock_calls == [call.stop_background_processes(), call.cleanup_spill_dir()]


class TestScrubSensitiveFields:
    def test_scrubs_known_sensitive_keys(self) -> None:
        event_dict = {"event": "test", "token": "secret-value", "password": "hunter2"}
        result = entrypoint._scrub_sensitive_fields(None, "info", event_dict)
        assert result["token"] == "[REDACTED]"
        assert result["password"] == "[REDACTED]"

    def test_preserves_non_sensitive_keys(self) -> None:
        event_dict = {"event": "test", "step": "parse", "status": "ok"}
        result = entrypoint._scrub_sensitive_fields(None, "info", event_dict)
        assert result["step"] == "parse"
        assert result["status"] == "ok"
