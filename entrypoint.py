# Copyright (c) 2026 MNKT
"""One-shot Fargate/Batch entrypoint for the marvin agent worker.

ECS Fargate launches one container per task with TASK_ENVELOPE_JSON set.
Resolves credentials, pulls S3 context, clones the repository, checks out the
work branch (develop) or the PR head (review), runs the agent in the clone,
writes a memory summary, then exits.

Exit codes:
    0 — the run succeeded
    1 — the run did not succeed: a failed outcome (llm_error, step_limit, output_limit) or a raised exception
    2 — setup/config failure (parse, credential, context pull, clone or branch error)
"""

import asyncio
import datetime as dt
import os
import sys
from typing import Any

import structlog
from pydantic import ValidationError

from marvin.context import ContextBundleService, CustomerContextBundle, MemoryEntry
from marvin.credentials import CredentialResolver
from marvin.llm import LLMMessage
from marvin.loop import LoopResult, RunOutcome
from marvin.models import TaskEnvelope
from marvin.runner import AgentRunner
from marvin.tools.coding import stop_background_processes
from marvin.tools.truncate import cleanup_spill_dir
from marvin.workspace import Workspace, WorkspaceError, checkout_branch, clone

_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "token",
        "secret",
        "ssn",
        "email",
        "credit_card",
        "authorization",
        "api_key",
    }
)


def _scrub_sensitive_fields(
    _logger: structlog.types.WrappedLogger,
    _method_name: str,
    event_dict: structlog.types.EventDict,
) -> structlog.types.EventDict:
    for key in _SENSITIVE_KEYS & event_dict.keys():
        event_dict[key] = "[REDACTED]"
    return event_dict


def configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _scrub_sensitive_fields,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


async def _run_agent(
    envelope: TaskEnvelope, api_key: str | None, context_bundle: CustomerContextBundle, workspace: Workspace
) -> LoopResult:
    messages: list[LLMMessage] = []
    for msg in envelope.conversation_history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            messages.append(LLMMessage.system(content))
        elif role == "assistant":
            messages.append(LLMMessage.assistant(content))
        else:
            messages.append(LLMMessage.user(content))

    runner = AgentRunner(
        agent=envelope.agent_config(api_key),
        session_id=envelope.session_id,
        context_bundle=context_bundle,
    )
    try:
        return await runner.chat(
            envelope.task_prompt(working_directory=str(workspace.path), work_branch=workspace.branch),
            conversation_history=messages,
            enable_tools=envelope.enable_tools,
            max_tool_iterations=envelope.max_tool_iterations,
        )
    finally:
        stop_background_processes()
        cleanup_spill_dir()  # after the sessions: their reader threads write into it


def _memory_content(task_id: str, result: LoopResult) -> str:
    """The memory entry for a run: its answer, or its outcome and any partial output."""
    if result.succeeded:
        return f"## {task_id}\n\n{result.text}\n"
    content = f"## {task_id}\n\nOutcome: {result.outcome} ({result.reason})\n"
    if result.text:
        content += f"\nPartial output:\n\n{result.text}\n"
    return content


def _clone_step(envelope: TaskEnvelope, log: Any) -> Workspace | None:
    """Clone the envelope's repository for the agent to run in. Returns None, once logged, when it fails."""
    log.info("Cloning repository", step="clone", status="start")
    try:
        workspace = clone(envelope, os.environ.get("GITHUB_TOKEN", ""))
    except WorkspaceError as exc:
        log.error("Failed to clone repository", step="clone", status="failed", error=str(exc))
        return None
    log.info("Repository cloned", step="clone", status="ok", workspace=str(workspace.path))
    return workspace


def _branch_step(envelope: TaskEnvelope, workspace: Workspace, log: Any) -> Workspace | None:
    """Check out the branch the agent works on in the clone. Returns None, once logged, when it fails."""
    log.info("Checking out the work branch", step="branch", status="start")
    try:
        workspace = checkout_branch(workspace, envelope, os.environ.get("GITHUB_TOKEN", ""))
    except WorkspaceError as exc:
        log.error("Failed to check out the work branch", step="branch", status="failed", error=str(exc))
        return None
    log.info("Work branch checked out", step="branch", status="ok", branch=workspace.branch)
    return workspace


def _write_memory_step(
    context_service: ContextBundleService, envelope: TaskEnvelope, result: LoopResult, log: Any
) -> None:
    log.info("Writing memory entry", step="write-memory", status="start")
    try:
        today = dt.datetime.now(tz=dt.UTC).date()
        memory_entry = MemoryEntry(
            date=today,
            filename=f"{today.isoformat()}.md",
            content=_memory_content(envelope.task_id, result),
        )
        context_service.push_memory(envelope.context_s3_prefix, memory_entry)
        log.info("Memory entry written", step="write-memory", status="ok")
    except Exception as exc:
        log.warning("Failed to write memory entry", step="write-memory", status="failed", error=str(exc))


def main() -> int:
    configure_logging()
    log: Any = structlog.get_logger(__name__)

    service = "agent-worker-entrypoint"
    environment = os.getenv("ENVIRONMENT", "production")
    structlog.contextvars.bind_contextvars(service=service, environment=environment, logger=__name__)

    # Step 1: Parse TASK_ENVELOPE_JSON
    raw = os.getenv("TASK_ENVELOPE_JSON", "")
    if not raw:
        log.error("TASK_ENVELOPE_JSON not set", step="parse", status="failed")
        return 2

    log.info("Parsing task envelope", step="parse", status="start")
    try:
        envelope = TaskEnvelope.model_validate_json(raw)
    except ValidationError as exc:
        # Inputs stay out of the log: an envelope may carry secrets such as agent.api_key.
        errors = exc.errors(include_url=False, include_input=False)
        log.error("Failed to parse task envelope", step="parse", status="failed", errors=errors)
        return 2

    structlog.contextvars.bind_contextvars(
        task_id=envelope.task_id,
        customer_id=envelope.customer_id,
        session_id=envelope.session_id,
        task_source_id=envelope.task_source_id,
        repository=envelope.repository,
        issue_url=envelope.issue_url,
        action=envelope.action,
    )
    log.info("Task envelope parsed", step="parse", status="ok")

    # Step 2: Resolve credentials
    log.info("Resolving credentials", step="resolve-credentials", status="start")
    try:
        api_key = CredentialResolver().resolve(envelope)
    except RuntimeError as exc:
        log.error("Failed to resolve credentials", step="resolve-credentials", status="failed", error=str(exc))
        return 2
    log.info("Credentials resolved", step="resolve-credentials", status="ok")

    # Step 3: Pull S3 context
    log.info("Pulling S3 context", step="pull-context", status="start", s3_prefix=envelope.context_s3_prefix)
    try:
        context_service = ContextBundleService()
        context_bundle = context_service.pull(envelope.context_s3_prefix)
    except Exception as exc:
        log.error("Failed to pull S3 context", step="pull-context", status="failed", error=str(exc))
        return 2
    log.info("S3 context pulled", step="pull-context", status="ok")

    # Step 4: Clone the repository
    workspace = _clone_step(envelope, log)
    if workspace is None:
        return 2

    # Step 5: Check out the work branch (develop) or the PR head (review); the agent and its tools run in the clone
    workspace = _branch_step(envelope, workspace, log)
    if workspace is None:
        return 2
    os.chdir(workspace.path)

    # Step 6: Run agent
    log.info("Running agent", step="run-agent", status="start")
    try:
        result = asyncio.run(_run_agent(envelope, api_key, context_bundle, workspace))
    except Exception as exc:
        log.error(
            "Agent run failed",
            step="run-agent",
            status="failed",
            outcome=RunOutcome.FAILED,
            reason="exception",
            error=str(exc),
        )
        return 1
    if result.succeeded:
        log.info("Agent run complete", step="run-agent", status="ok", response_length=len(result.text))
    else:
        log.error(
            "Agent run failed",
            step="run-agent",
            status="failed",
            outcome=result.outcome,
            reason=result.reason,
            detail=result.detail,
            error_class=result.error_class,
            attempts=result.attempts,
        )

    # Step 7: Write memory summary, for a failed run too
    _write_memory_step(context_service, envelope, result, log)

    exit_code = 0 if result.succeeded else 1
    log_exit = log.info if result.succeeded else log.error
    log_exit(
        "Task complete",
        step="exit",
        exit_code=exit_code,
        outcome=result.outcome,
        reason=result.reason,
        error_class=result.error_class,
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
