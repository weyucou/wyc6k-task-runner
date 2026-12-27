# Architecture — marvin

marvin is the **agent runtime** of the WYC6k system. It provides the LLM harness, tool profiles, and SQS-based task dispatch that agent workers use to process tasks.

For the full system architecture see [weyucou/wyc6k-spec](https://github.com/weyucou/wyc6k-spec).

## Responsibility

marvin is a stateless worker. It receives a hydrated context bundle (pulled from S3 by the worker entrypoint) and a task description, then runs an `AgentRunner` loop to completion. It does not own scheduling, dispatch, or customer identity — those belong to jones.

## Worker Paths

Three execution modes share the `marvin/` codebase. Choose based on deployment context:

| Mode | Entry point | Invocation | When to use |
|------|------------|------------|-------------|
| **SQS consumer** | `marvin/worker.py` | `python -m marvin` | Long-lived container polling an SQS queue (e.g. ECS service) |
| **One-shot Fargate** | `entrypoint.py` | container `ENTRYPOINT` | ECS Fargate RunTask per task — container starts, runs one `TaskEnvelope`, exits |
| **Launcher** | `marvin/launchers/` | `python -m marvin.launchers` | Polls SQS and starts one one-shot container per `TaskEnvelope`: local `docker run` (`COMPUTE_BACKEND=docker`) or `ecs:RunTask` (`COMPUTE_BACKEND=ecs`) |

### One-shot Fargate flow (`entrypoint.py`)

```
ECS RunTask (TASK_ENVELOPE_JSON env var)
    ↓
entrypoint.py
    1. Parse   — TaskEnvelope.model_validate_json(TASK_ENVELOPE_JSON) (v1 contract)
    2. Resolve — CredentialResolver.resolve(envelope) → GITHUB_TOKEN env var; returns the LLM api_key
    3. Pull    — ContextBundleService.pull(context_s3_prefix) → CustomerContextBundle
    4. Clone   — workspace.clone(envelope, GITHUB_TOKEN) → <WORKSPACE_ROOT>/<mkdtemp>/<name>
    5. Branch  — workspace.checkout_branch(workspace, envelope, GITHUB_TOKEN) → work branch | PR head, then os.chdir into the clone
    6. Run     — AgentRunner(agent=envelope.agent_config(api_key)).chat(envelope.task_prompt(working_directory=<clone>, work_branch=<branch>), ...) in the clone
    7. Memory  — ContextBundleService.push_memory(...) → daily memory file on S3: the answer, or "Outcome: failed (<reason>)" and any partial output
    8. Exit    — 0 (run succeeded) | 1 (run failed: llm_error, step_limit, output_limit or an exception) | 2 (setup/config failure, the clone and branch included)
```

The one-shot path never polls SQS. `TASK_ENVELOPE_JSON` is injected by the ECS task definition override at launch time (see `wyc6k-infra`).

**Clone** (`marvin/workspace.py`, `step=clone`):

- `gh api user` gives the git identity: `user.name=<login>`, `user.email=<id>+<login>@users.noreply.github.com`. It runs first, so a bad token fails before anything is written.
- The run dir is `tempfile.mkdtemp(dir=WORKSPACE_ROOT)` (default `/workspace`); `task_id` is never part of the path. The clone goes in `<run dir>/<name>`, which must resolve inside the root. A `repository` name of `.` or `..` is already rejected at parse.
- `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' clone --filter=blob:none https://github.com/<repository>.git <dir>`, then the same helper and the identity are written with `git config --local`, so the agent's `git push` and `gh` need no setup. Nothing is written to the global gitconfig.
- The token reaches git and gh only as `GH_TOKEN` in the child environment: never in the URL, argv, `.git/config`, the logs or the prompt. `WorkspaceError` messages have it replaced by `[REDACTED]`.
- No GitHub token (neither `github_token_secret_id` nor `GITHUB_TOKEN`) exits `2`; there is no anonymous clone.
- The coding tools resolve paths against the process cwd, so the `os.chdir` moves all of them into the clone.

**Branch** (`marvin/workspace.py`, `step=branch`):

- `develop` works on `branch_name(n, title)`, the title read with `gh issue view <n> --repo <repository> --json title`. The name is `<type>/<n>-<short-description>`:
  - `<type>` comes from the title's conventional prefix (`fix(api)!:` too): `bug`/`fix` → `fix`, `chore`/`ci`/`docs`/`refactor` → `chore`, anything else or none → `feature`.
  - `<short-description>` is the first 4 `[a-z0-9]` words after the prefix, folded to ASCII, or `issue` when none are left. The title is untrusted and reaches nothing else.
- When `origin/<branch>` exists, `git switch <branch>` continues it: a failed run's message is redelivered, and the retry picks up the earlier work. Otherwise `git switch --no-track -c <branch> origin/<default>`, with the default branch read from `origin/HEAD`. The new branch has no upstream, so its first push needs `git push -u origin <branch>`; with `origin/<default>` as its upstream, a plain `git push` would be refused or go to the default branch.
- `review` checks out the PR head with `gh pr checkout <n>`. A `/pull/<n>` URL names the PR. An `/issues/<n>` URL needs exactly one open PR in `repository` among the issue's `closedByPullRequestsReferences`, which lists only PRs that use a closing keyword, merged ones included; `gh pr view --json state` keeps the open ones. The branch is read back from git, since gh names it (a fork's PR can get another name).
- The prompt starts with the environment block, in the spec's order: `Working directory`, `Repository`, `Issue`, `Work branch`, `Action`.
- Any failure, including a review issue without exactly one open PR, exits `2` before the agent starts. `Workspace` keeps `branch`, `default_branch` and `pr_number` for the delivery check ([#120](https://github.com/weyucou/wyc6k-task-runner/issues/120)).

### Launcher flow (`marvin/launchers/`)

The launcher runs the one-shot path under the production contract (same image, same `entrypoint.py`, `TASK_ENVELOPE_JSON` env var) from an SQS queue. Usage and settings: [README → Local Docker run](README.md#local-docker-run).

```
SQS receive_message (consumer.poll_once)
    ↓ TaskEnvelope.model_validate_json(body)      invalid → message left (→ DLQ)
get_launcher()  ← COMPUTE_BACKEND
    ├─ docker: docker run --rm -e TASK_ENVELOPE_JSON -e CUSTOMER_ID … <AGENT_WORKER_IMAGE>   (blocks, heartbeats)
    └─ ecs:    ecs.run_task(FARGATE, awsvpc, containerOverrides[agent-worker]: TASK_ENVELOPE_JSON, CUSTOMER_ID)
    ↓
entrypoint.py in the container (exit 0 run succeeded | 1 run failed | 2 setup failure)
    ↓
LaunchResult.success → delete_message, else leave the message for redelivery
```

The body is forwarded unchanged as `TASK_ENVELOPE_JSON`; it is validated, never re-serialised.

| Backend | `success` means | On failure |
|---------|-----------------|------------|
| `docker` | the container exited `0`: the run succeeded | exit `1` (the run failed: `llm_error`, `step_limit`, `output_limit` or an exception), exit `2` (setup failure) or a docker error such as `125` leaves the message: it is redelivered after `VISIBILITY_TIMEOUT`, then dead-lettered by the queue's redrive policy |
| `ecs` | ECS accepted the task (task ARN, no `failures`) | an API error or `failures` leaves the message. `run_task` is asynchronous, so failures after dispatch surface in ECS task state / CloudWatch, not SQS |

- **Heartbeat**: while a container runs, the docker backend extends the message visibility every `VISIBILITY_TIMEOUT/2` (`consumer.extend_visibility`), so a long task is not launched twice. SQS caps visibility at 12 h after receipt.
- **Sequential**: envelopes run one at a time; only the running message is heartbeated, so keep `MAX_MESSAGES=1` with `docker` (the launcher logs a warning at startup otherwise).
- **At-least-once**: if `delete_message` fails after a successful task, the launcher logs `Task succeeded but delete_message failed` and the error propagates to the poll loop's retry. The message is redelivered, so the task runs again.
- **No secrets in argv**: values reach the container via the `docker` process env and name-only `-e NAME`, so neither the envelope nor credentials appear in `ps`. Linux caps one env var at 128 KiB; a larger envelope fails to start and its message is left.
- **ECS override limit**: container overrides total at most 8 KiB, so a large `TASK_ENVELOPE_JSON` (e.g. long `conversation_history`) fails `run_task` with `InvalidParameterException`. This limit already applies to the production path.
- **ECS config**: the infra stack (`wyc6k-infra` `stacks/ecs-agent-worker.yaml`) publishes the cluster and task-definition ARNs to SSM at `/wyc6k/agent-infra/<stage>/agent_worker_cluster_arn` and `.../agent_worker_task_definition_arn`; the container is named `agent-worker`.
- **Shutdown**: SIGTERM or SIGINT sent to the launcher process stops the loop once the running container exits; the launcher never stops a container itself.
  - Ctrl-C in a terminal reaches the whole foreground process group, including the `docker run` child, which forwards SIGINT to the container. The agent is interrupted and exits non-zero, and its message is left for redelivery.
  - `docker compose stop` sends SIGTERM, then kills the launcher after the 10 s grace period. A running agent container keeps going (`--rm` removes it), but nothing deletes its message, so it is redelivered once visibility expires and the task runs again.
- **Docker socket**: the `local-runner` compose profile mounts `/var/run/docker.sock`, which gives the launcher full control of the host Docker daemon. Local use only.
- **Router Lambda**: the planned `duration_hint` router can reuse `get_launcher("ecs")` / `EcsLauncher` directly.

### Building & publishing the agent-worker image

The image can be built and pushed to ECR either automatically (via `.github/workflows/build-image.yml` on push to `main`) or manually from a developer workstation. Both paths produce the same artifact tags: `latest` plus `sha-<short-sha>`.

Prerequisites:

- Docker with BuildKit + buildx (`docker buildx version` to confirm)
- AWS credentials authenticated to the **dev** account with permission to push to the `weyucou/agent-worker` ECR repository (the active shell is the auth boundary — do **not** pass `--profile` flags or set `AWS_PROFILE` in these snippets unless your local setup requires it)
- The ECR repository `weyucou/agent-worker` must exist in the target account/region (create it once via `aws ecr create-repository --repository-name weyucou/agent-worker`)

Manual build + push:

```bash
# 0. Substitute these for your environment
AWS_ACCOUNT_ID=610714125210               # weyucou dev account
AWS_REGION=us-west-2                      # ECR repo region
SHORT_SHA=$(git rev-parse --short HEAD)
ECR_URI=${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/weyucou/agent-worker

# 1. Build (multi-stage, fargate dep-group, ~390 MB)
docker buildx build --platform linux/amd64 \
  -t weyucou/agent-worker:local \
  -t ${ECR_URI}:latest \
  -t ${ECR_URI}:sha-${SHORT_SHA} \
  --load .

# 2. Verify size before pushing (AC #7: < 2 GB)
docker image inspect weyucou/agent-worker:local --format '{{.Size}}'

# 3. Authenticate Docker to ECR (12-hour token)
aws ecr get-login-password --region ${AWS_REGION} \
  | docker login --username AWS --password-stdin ${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

# 4. Push both tags
docker push ${ECR_URI}:latest
docker push ${ECR_URI}:sha-${SHORT_SHA}

# 5. Verify
aws ecr describe-images --repository-name weyucou/agent-worker --region ${AWS_REGION} \
  --query 'imageDetails[?contains(imageTags, `latest`) || contains(imageTags, `sha-'${SHORT_SHA}'`)].[imageTags,imageSizeInBytes,imagePushedAt]' \
  --output table
```

Automated build + push (GHA workflow):

The workflow at `.github/workflows/build-image.yml` performs the same five steps on push to `main` using the OIDC IAM role configured via repository variables `AWS_REGION` and `ECR_PUSH_ROLE_ARN`. Until those repo variables are set the workflow will fail at step 3 (`configure-aws-credentials`) — until then, use the manual procedure above. On a pull request it runs only step 1, the build, with no push and no AWS credentials.

## End-to-end pipeline tests

`tests/integration/` walks a `TaskEnvelope` through the whole pipeline and
asserts on real state at every hop. AWS is served in-process by moto
(`@mock_aws()`) — no Docker daemon, no LocalStack, no network.

| Scenario | Path exercised |
|----------|----------------|
| Short task (`duration_hint_seconds=300`) | SQS → inline execution → `github_issue` comment → S3 daily memory; asserts no ECS task was started |
| Medium task (`duration_hint_seconds=3600`) | SQS → `ecs:RunTask` on the `agent-worker` task definition → the recorded `TASK_ENVELOPE_JSON` override drives `entrypoint.main()` → PR link on the issue → S3 memory |
| Malformed envelope | `marvin.worker.poll_once` fails to parse and never deletes the message → SQS redrives it to the shared DLQ after `maxReceiveCount=3` |

Only two boundaries are stubbed, both outside AWS:

| Boundary | Stand-in |
|----------|----------|
| LLM | A scripted OpenAI-compatible endpoint on localhost. The agent reaches it through the real `OpenAIClient` (`LLMProvider.VLLM`), so tool serialisation, the tool-call loop and tool execution are production code. |
| GitHub | A recording `gh` executable placed at the front of `PATH`, capturing each invocation's arguments and the token it ran with. The clone and branch steps read a local bare repository: `fake_remote` (`tests/conftest.py`) maps `https://github.com/` to it with a `url.<file>.insteadOf` rule in `GIT_CONFIG_*` env vars. |

**Routing is not runtime code.** Choosing Lambda / Fargate / Batch belongs to
`wyc6k-task-manager` (see the Repository Responsibility Boundary in
`wyc6k-spec`). The tests drive that step through
`tests/integration/control_plane.py`, a stand-in that mirrors the documented
contract; it must never move into `marvin/`.

## Package Structure

| File | Purpose |
|------|---------|
| `marvin/models.py` | `TaskEnvelope` (v1 wire contract), `AgentSpec`, `TaskAction`, `AgentConfig`, `LLMProvider`, `ToolProfile` — Pydantic models |
| `marvin/worker.py` | SQS consumer loop entry point (`python -m marvin`) |
| `marvin/launchers/` | Launcher (`python -m marvin.launchers`): SQS → one agent-worker container per envelope, `COMPUTE_BACKEND=docker\|ecs` |
| `marvin/runner.py` | `AgentRunner` — builds the prompt and tool list, applies rate limiting, runs the tool-call loop |
| `marvin/loop.py` | `run_tool_loop()` — the tool-call loop, shared by every provider client |
| `marvin/context.py` | `ContextBundleService` — reads customer context from S3 |
| `marvin/workspace.py` | `clone()` — the per-run clone of the envelope's repository, with credentials and git identity; `checkout_branch()` — the work branch or the PR head in it |
| `marvin/llm/` | LLM clients (Anthropic, Gemini, OpenAI, Ollama); error classes and the retry policy (`retry.py`) |
| `marvin/tools/` | Tool base classes, registry, built-in tools, coding tools, `ToolPolicy` (`policy.py`), URL checks (`urls.py`) |
| `marvin/rate_limiter.py` | Thread-safe sliding-window rate limiter (keyed by agent name) |

## TaskEnvelope (v1)

`TaskEnvelope` (`marvin/models.py`) is the v1 wire contract, field for field. The contract lives in wyc6k-spec ([docs/architecture.md §TaskEnvelope](https://github.com/weyucou/wyc6k-spec/blob/main/docs/architecture.md#taskenvelope-sqs-message-payload), ADR-008): change it there first.

- **Task**: `repository` (`owner/name`), `issue_url` (an issue or PR in `repository`) and `action` (`develop` | `review`). `task_prompt()` builds the agent's task from them, then appends the optional `user_message`. Its `working_directory` and `work_branch` arguments add those lines to the environment block; `entrypoint.py` passes both, `marvin/worker.py` neither.
- **`agent` block** (`AgentSpec`): `provider`, `model_name` and `tool_profile` (lowercase) are required; `max_tokens`, `tools_allow` and `tools_deny` are optional. `agent_config(api_key)` builds the runner's `AgentConfig` from it. `provider: bedrock` parses, but has no client until [#80](https://github.com/weyucou/wyc6k-task-runner/issues/80).
- **No secrets on the wire**: `agent.api_key` is rejected. `CredentialResolver.resolve()` returns the key from `anthropic_api_key_secret_id` or `ANTHROPIC_API_KEY`. Endpoints such as `base_url` come from the runner environment (`OPENAI_BASE_URL` for `vllm`).
- **Step limit**: `max_tool_iterations` (`1..200`, default 10) caps a run's LLM calls before the hand-off call ([AgentRunner](#agentrunner)).
- **Parse errors** name the field in the pydantic `loc`: an unknown `schema_version`, a missing `repository`, a `repository` name of `.` or `..`, an `issue_url` outside `repository`, a `max_tool_iterations` outside `1..200`. `entrypoint.py` exits `2`. Unknown fields are ignored.
- **Runner-internal**: `session_id` (defaults to `task_id`), `conversation_history` and `enable_tools`.

## TaskEnvelope flow

```
SQS → poll_once() → TaskEnvelope.model_validate_json()
    → CredentialResolver.resolve(envelope)  # GITHUB_TOKEN env var; returns the LLM api_key (Anthropic agents only)
    → ContextBundleService.pull(context_s3_prefix)  # CLAUDE.md, SOPs, README.md, MEMORY.md, newest memory files
    → AgentRunner(agent=envelope.agent_config(api_key), session_id=str, context_bundle=CustomerContextBundle)
    → runner.chat(envelope.task_prompt(), ...)
    → run_tool_loop()  # marvin/loop.py: one client.generate() per turn, retried on a transient error; ToolPolicy checks each tool call, ToolRegistry runs it; returns LoopResult
    → result dict → delete SQS message when the run succeeded, else leave it for redelivery (→ DLQ)
```

## MemorySearchTool in stateless mode

`MemorySearchTool.execute()` returns an empty result in stateless mode. The tool is still registered in the registry so agents that reference it do not error — they simply receive "Memory search not available in stateless mode."

## AgentRunner

`marvin/runner.py` — builds the system prompt and tool list, then runs the tool-call loop: `run_tool_loop()` in `marvin/loop.py`, shared by every provider client. Clients implement single-call `generate()` only.

- Returns a `LoopResult`: `outcome` (`succeeded` | `failed`), `reason` (`llm_error` | `step_limit` | `output_limit`), the output `text` and the history
- A failed LLM call fails the run (`llm_error`), unless [a retry](#errors-and-retries) succeeds; the error goes to the log, never to memory
- Step limit: the envelope's `max_tool_iterations` LLM calls per task: `1..200`, default 10; a retry does not count (`DEFAULT_MAX_TOOL_ITERATIONS` and `MAX_TOOL_ITERATIONS_LIMIT` in `marvin/definitions.py`). A value outside the bound fails the parse naming the field, and `entrypoint.py` exits `2`. At the limit, the loop appends `STEP_LIMIT_PROMPT` and makes one hand-off call, which asks for the completed work, the remaining work and the state of the workspace
  - The hand-off call keeps the tool definitions, which a history with tool calls needs, and sets tool choice to none (`ToolChoice.NONE`): Anthropic `{"type": "none"}`, OpenAI/vLLM `"none"`, Gemini function calling mode `NONE`. Ollama has no tool choice, so it is sent no tools
  - A tool call in the reply is not run. The run fails (`step_limit`), and the hand-off is its output text, written to memory
- A reply cut off at `max_tokens` gets another turn: its tool calls are skipped and the model is asked to reissue them, or it is asked to continue its text. `MAX_CONTINUATIONS` (3) such replies in a row get another turn; the next one fails the run (`output_limit`)
- Sends only the agent's allowed tools; `ToolPolicy` rejects calls to any other ([Tool System → Enforcement](#enforcement))
- Rate limiting between LLM calls
- System prompt: the task's `context_bundle` (`CustomerContextBundle`, pulled from S3 per task), then `agent.system_prompt`. The bundle part holds CLAUDE.md, the SOPs and the project goals, then `MEMORY.md` and the newest memory entries. `pull()` reads at most `MEMORY_RECENT_ENTRIES` (default 7) memory files, and `MEMORY.md` plus the entries are capped at `MEMORY_CONTEXT_MAX_CHARS` (default 20 000) characters. `worker.py` and `entrypoint.py` both pass the bundle, so both paths send the same prompt.

## Tool System

All tools inherit from `BaseTool` (`marvin/tools/base.py`) and are registered via `register_builtin_tools()`.

A tool reports failure with `ToolResult.from_error(message, output=partial_output)`. The model receives `ToolResult.to_model_content()` — the partial output, then `Error: <message>` — flagged as an error result (Anthropic `is_error`, Gemini `error` key).

`to_model_content()` also caps every result, by default at 2,000 lines / 50 KB, notice included (`marvin/tools/truncate.py`, [README → Tool output cap](README.md#tool-output-cap)). It is the backstop for every tool and keeps the head. `read` (head, with the `offset` to continue) and `exec` / `process` (tail, in bounded memory) cut their own output first, and the backstop leaves it as it is. Cut output goes to a spill file in a per-run directory, which `entrypoint.py` and `worker.py` delete after `stop_background_processes()`.

### Tool Profiles

| Profile | Tools |
|---------|-------|
| `MINIMAL` | None: LLM response only |
| `CODING` | File I/O, file search (`grep`, `glob`), shell, web fetch/search, memory, GitHub issues and PRs. Not `calculator` or `get_datetime` |
| `MESSAGING` | None: it matches name prefixes (`send`, `slack`, …) that no registered tool has |
| `FULL` | All registered tools (the default) |

`tools_allow` adds tools to the profile; `tools_deny` removes them (`AgentConfig.get_allowed_tools`). Exact lists: [README → Tool Profiles](README.md#tool-profiles).

### Enforcement

```
AgentRunner.run()
    allowed = agent.get_allowed_tools(registry.list_tools())   # once per run, ∩ tool_names if given
    → tool list sent to the model: allowed tools only (none → tools=None, same loop)
    → run_tool_loop(before_tool_call=ToolPolicy(allowed))
        each tool call → ToolPolicy: not allowed → "Error: Tool '<name>' is not available …"
                       → caller's hook (AgentRunner(before_tool_call=...)): a string → "Error: <reason>"
                       → require_approval → log "auto-approved <name> (unattended run)"
                       → ToolRegistry.execute()
```

- `before_tool_call` (`marvin/loop.py`) is the only hook point. A rejected call never reaches the registry; the model receives the reason as the tool result.
- Runs are unattended, so `require_approval` tools that are allowed run and are logged. `tools_deny` is the gate.
- `web_fetch` and `browser_fetch` open URLs through `safe_urlopen` (`marvin/tools/urls.py`): http(s) only, and no loopback, link-local (IMDS, ECS task metadata), unspecified or `fd00:ec2::254` address, checked again on each redirect.

What is not enforced (root `exec` with the full environment, paths, DNS rebinding): [README → Tool enforcement](README.md#tool-enforcement).

### Coding Tools

Core tools (date/time, calculator, web search, page fetch, memory) are listed in [README → Available Tools](README.md#available-tools).

| Tool | `require_approval` | Description |
|------|-------------------|-------------|
| `ReadTool` | No | Read file contents |
| `WriteTool` | Yes | Write/overwrite a file |
| `EditTool` | Yes | Targeted string replacement |
| `ApplyPatchTool` | Yes | Apply a unified diff via the `patch` CLI |
| `ExecTool` | Yes | Run shell commands (includes `gh` CLI) |
| `ProcessTool` | Yes | Manage long-running background shell sessions |
| `WebFetchTool` | No | Fetch URL content as plain text |
| `GitHubIssueTool` | No | Issue actions via `gh` |
| `GitHubPRTool` | No | Pull request actions via `gh` |

## LLM Clients

`BaseLLMClient` ABC with implementations for:
- Anthropic Claude
- Google Gemini
- Ollama (local)
- OpenAI / vLLM

Provider and model are set per task, by the envelope's `agent` block.

### Errors and retries

A client raises a failed API call as a `ProviderError` with an `ErrorClass`. `generate_with_retry()` (`marvin/llm/retry.py`) wraps each `generate()` call and retries `transient` errors. The SDKs' own retries are off, so attempts are not multiplied.

| Class | Errors | Retried |
|-------|--------|---------|
| `transient` | 408, 409, 429, 5xx; a dropped connection or a timeout | Yes |
| `quota` | 402; a 400 or 429 that says a quota, credit balance or spend limit is used up | No |
| `context_overflow` | 413; a message that says the conversation is over the context limit | No |
| `fatal` | Any other status (auth, invalid request); a reply that cannot be parsed | No |

- The delay is the server's `retry-after-ms` or `retry-after` (Gemini: `RetryInfo`), else a backoff: 2 s, doubled up to 10 s. When the server asks for more than 60 s, the call fails at once. Settings: [README → LLM retry settings](README.md#llm-retry-settings)
- `x-should-retry` from the server overrides `transient` and `fatal`
- Gemini says "quota" in a per-minute 429 too: it is `quota` only when the violated quota's ID names a daily one
- Each retry logs its attempt number, delay and class. An error that ends the run is logged with `error_class` and `attempts`

## Multi-Tenancy

Each `TaskEnvelope` carries one customer's `customer_id` and `context_s3_prefix`. `ContextBundleService` (`marvin/context.py`) reads context and writes memory only under the customer root of that prefix, and the secret IDs name that customer's credentials. Tools are not scoped per customer: they run with the worker's permissions ([README → Tool enforcement](README.md#tool-enforcement)).
