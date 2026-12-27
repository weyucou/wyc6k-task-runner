# CLAUDE.md

This file provides guidance to AI agents (Claude Code and similar) when working with this repository. Keep it accurate and concise — agents read it on every session start.

Org-wide conventions (coding style, error handling, branching, testing, tool preferences) are defined in the system-level `~/.claude/CLAUDE.md` and apply automatically. Only include sections below that are **project-specific** or **override an org default**.

## Project Overview

wyc6k-task-runner is the agent execution layer of the WYC6k multi-tenant agent harness. It provides a stateless SQS worker (`marvin/`) that dequeues `TaskEnvelope` messages, pulls per-customer context (CLAUDE.md, SOPs, memories) from S3, runs an LLM agent through a tool-call loop, and returns results. The worker supports multiple LLM providers (Anthropic, Gemini, Ollama, vLLM) and four tool profiles (MINIMAL, CODING, MESSAGING, FULL). Task scheduling and customer identity are managed by a separate service (`wyc6k-task-manager`). For system-wide design, see [weyucou/wyc6k-spec](https://github.com/weyucou/wyc6k-spec).

## Key Files

| File | Purpose |
|------|---------|
| `marvin/models.py` | `TaskEnvelope` (v1 wire contract), `AgentSpec` (its `agent` block), `TaskAction`, `AgentConfig` (runner-internal), `LLMProvider`, `ToolProfile` — core Pydantic models |
| `marvin/worker.py` | SQS consumer loop and `main()` entry point (`python -m marvin`) |
| `marvin/__main__.py` | Module entry point — delegates to `worker.main()` |
| `marvin/launchers/` | Launcher (`python -m marvin.launchers`): SQS → `DockerLauncher` (`docker run`) or `EcsLauncher` (`ecs:RunTask`) per envelope, chosen by `get_launcher()` from `COMPUTE_BACKEND` |
| `marvin/launchers/consumer.py` | Launcher SQS loop: validate, launch, delete the message only on success; visibility heartbeat |
| `Dockerfile.launcher` | Launcher image for the `local-runner` compose profile (CI builds only `Dockerfile`) |
| `marvin/runner.py` | `AgentRunner` — builds the LLM client, registers tools, sends only the agent's allowed tools, runs the tool-call loop (`run_tool_loop`) with `ToolPolicy`. System prompt = context bundle (incl. `MEMORY.md` + newest memory entries, capped at `MEMORY_CONTEXT_MAX_CHARS`) + `agent.system_prompt` |
| `marvin/loop.py` | `run_tool_loop()` — the one tool-call loop; calls the provider client's single-call `generate()` each turn, through `generate_with_retry()`; a `before_tool_call` hook can reject a call; returns a `LoopResult` (`RunOutcome`, `FailureReason`, `ErrorClass`). At the step limit (`max_tool_iterations`), one hand-off call (`STEP_LIMIT_PROMPT`, same tools, `ToolChoice.NONE`) ends the run as `step_limit` |
| `marvin/context.py` | `ContextBundleService` — `pull()` reads customer context from S3 (only the newest `MEMORY_RECENT_ENTRIES` memory files); `push_memory()` writes daily memory entries |
| `marvin/workspace.py` | `clone()` — clones the envelope's `repository` into a new run dir under `WORKSPACE_ROOT`, with the `gh auth git-credential` helper and the token user's git identity in `.git/config`. `checkout_branch()` — develop: the `branch_name()` work branch, reused when `origin` has it; review: the PR head (`gh pr checkout`), an `/issues/<n>` URL needing exactly one open closing PR. `entrypoint.py` runs the agent in the clone. Every git/gh call goes through `_run()` |
| `marvin/llm/factory.py` | `create_llm_client()`, `create_client_from_agent_config()` |
| `marvin/llm/` | LLM client implementations: Anthropic, Gemini, Ollama, OpenAI/vLLM. Each maps `generate()`'s `tool_choice` (`ToolChoice`) to its provider; Ollama has none, so `NONE` sends no tools |
| `marvin/llm/retry.py` | `ProviderError` — a failed API call as a client raises it, with its `ErrorClass` (`transient`, `quota`, `context_overflow`, `fatal`). `generate_with_retry()` — the one retry policy (`RetryPolicy`): retries `transient` only, honours `retry-after` up to a cap |
| `marvin/rate_limiter.py` | Thread-safe sliding-window rate limiter, keyed by agent name (`str`) |
| `marvin/tools/registry.py` | `ToolRegistry` — maps tool names to `BaseTool` instances; serialises for each provider |
| `marvin/tools/builtin.py` | Core tools (`get_datetime`, `calculator`, `web_search` via zaatar, `browser_fetch`, `memory_store`/`memory_retrieve` sharing one per-run dict, `memory_search`) and `register_builtin_tools()`; `memory_search` is a no-op in stateless mode |
| `marvin/tools/coding.py` | File I/O, search (ripgrep: `grep`, `glob`), `apply_patch`, `exec`/`process`, `web_fetch`, GitHub issue/PR tools |
| `marvin/tools/truncate.py` | Tool output cap: `cap_head` (the backstop in `ToolResult.to_model_content()`), `OutputCapture` (bounded tail for `exec`/`process`), the per-run spill dir (`cleanup_spill_dir()`) |
| `marvin/tools/policy.py` | `ToolPolicy` — `AgentRunner`'s `before_tool_call` hook: rejects calls outside the agent's allowed tools, logs auto-approved `require_approval` calls |
| `marvin/tools/urls.py` | `check_url()`, `safe_urlopen()` — http(s) only; refuses loopback, link-local and metadata addresses, on each redirect too |
| `marvin/definitions.py` | S3 path length constants, `DEFAULT_MAX_TOOL_ITERATIONS` (10) and `MAX_TOOL_ITERATIONS_LIMIT` (200; the spec's bound is `1..200`), enum base classes |
| `marvin/functions.py` | `get_s3_client()` (respects `S3_ENDPOINT_URL`), `uuidv7()` |
| `tests/` | pytest tests (no Django test runner) |
| `tests/fake_llm.py` | `FakeLLMClient` — scripted LLM for loop tests (`fake_text`, `fake_tool_calls`, `fake_max_tokens`, `fake_provider_error`); records each request. `fake_retry_policy()` retries without sleeping. `RecordingTool` records each tool call |
| `tests/conftest.py` | `fake_remote` — serves `https://github.com/<owner>/<name>.git` from local bare repos (`FakeRemote.add()`, `add_branch()`) through `GIT_CONFIG_*` `insteadOf`, with git kept off the developer's gitconfig and `WORKSPACE_ROOT` under `tmp_path` |
| `tests/fixtures/envelopes/` | The spec's example v1 envelopes (verbatim) and the sender's pre-contract shape, which must fail |
| `tests/integration/` | End-to-end pipeline tests (SQS → agent → GitHub → S3 memory) on moto; `control_plane.py` holds the routing stand-in that belongs to `wyc6k-task-manager` |
| `pyproject.toml` | Project config; pure Python, no Django deps |

## Architecture

See [weyucou/wyc6k-spec — Architecture](https://github.com/weyucou/wyc6k-spec/blob/main/docs/architecture.md) for system-wide design, task processing flow, S3 context layout, tool profiles, and LLM provider details.

## Development Commands

```bash
uv run pytest              # run tests
uv run pytest tests/integration  # end-to-end pipeline tests (moto; no Docker daemon)
uv run ruff check          # lint
uv run ruff format         # format
python -m marvin           # start the SQS worker
python -m marvin.launchers # start the launcher (one agent-worker container per envelope)
docker compose --profile local-runner up -d  # LocalStack + launcher (see README → Local Docker run)
```

Key environment variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `SQS_QUEUE_URL` | — | **Required.** SQS queue to poll |
| `SQS_ENDPOINT_URL` | — | LocalStack override (`http://localhost:4566`) |
| `S3_ENDPOINT_URL` | AWS regional endpoint | LocalStack override |
| `AWS_DEFAULT_REGION` | `ap-northeast-1` | AWS region |
| `POLL_INTERVAL_SECONDS` | `5` | Sleep between polls |
| `VISIBILITY_TIMEOUT` | `300` | SQS message visibility timeout (seconds) |
| `SQS_WAIT_TIME_SECONDS` | `20` | Long-poll wait per SQS receive call |
| `MAX_MESSAGES` | `1` | Messages per SQS receive call |
| `MEMORY_RECENT_ENTRIES` | `7` | Newest memory files `pull()` reads from S3 |
| `MEMORY_CONTEXT_MAX_CHARS` | `20000` | Character budget for `MEMORY.md` + recent memory entries in the system prompt |
| `COMPUTE_BACKEND` | `docker` | Launcher backend: `docker` or `ecs`; anything else fails fast |
| `AGENT_WORKER_IMAGE` | `weyucou/agent-worker:latest` | Image the docker backend runs |
| `DOCKER_NETWORK` | — | `docker run --network` (compose: `wade_default`) |
| `ECS_CLUSTER`, `ECS_TASK_DEFINITION`, `ECS_SUBNETS`, `ECS_SECURITY_GROUPS` | — | Required for the `ecs` backend |
| `MARVIN_TOOL_OUTPUT_MAX_LINES` | `2000` | Most lines of a tool result the model sees, notice included (min `10`) |
| `MARVIN_TOOL_OUTPUT_MAX_BYTES` | `51200` | Most UTF-8 bytes of a tool result the model sees, notice included (min `1024`) |
| `WORKSPACE_ROOT` | `/workspace` | Root of the per-run clones (`marvin/workspace.py`) |
| `LLM_MAX_RETRIES` | `4` | Retries per LLM call on a transient error |
| `LLM_RETRY_BASE_DELAY_SECONDS` | `2` | Delay before the first retry; doubles with each retry |
| `LLM_RETRY_MAX_DELAY_SECONDS` | `10` | Cap on that delay |
| `LLM_RETRY_AFTER_MAX_SECONDS` | `60` | Longest server-requested delay (`retry-after`) to wait for; a longer one fails the call |

Full launcher settings: README → Launcher settings.

## Do Not

- Do not add Django, psycopg, or DRF dependencies to `marvin/`.
- `RateLimiterRegistry` uses `str` keys (agent names), not `int` (DB IDs).
- Do not store state between task executions — the worker is stateless by design; each task gets a fresh context bundle from S3.
- Do not add a tool-call loop to a provider client — `marvin/loop.py` owns it; clients implement single-call `generate()` only.
- Do not retry inside a provider client or enable SDK retries — `marvin/llm/retry.py` owns retries; clients raise a failed call as a `ProviderError`.
- Do not register a tool whose CLI or package the agent-worker image (`Dockerfile`) lacks. `REGISTERED_TOOLS` in `tests/test_tools.py` pins the registered names; update it with the README tool tables.
- Do not let tool output reach the conversation uncapped: it goes through `ToolResult.to_model_content()` (or `cap_head`), and a tool that buffers a stream uses `OutputCapture` (`marvin/tools/truncate.py`).
- Do not open a model-supplied URL with `urlopen` — use `safe_urlopen` (`marvin/tools/urls.py`).
- Do not put the GitHub token in a URL, argv or git config — the harness's git/gh calls go through `workspace._run()`, which passes it as `GH_TOKEN` for the `gh auth git-credential` helper.
- Do not change the `entrypoint.py` contract (`TASK_ENVELOPE_JSON` in; exit `0` = the run succeeded, `1` = the run failed (`llm_error`/`step_limit`/`output_limit`/exception), `2` = setup failure) without updating `marvin/launchers/` — the launcher deletes SQS messages on exit `0` only.
- Do not change `TaskEnvelope`'s wire fields here first — weyucou/wyc6k-spec owns the contract (ADR-008); land the spec change, then conform.
