# wyc6k-task-runner

The **agent runtime** of the WYC6k multi-tenant agent harness. Dequeues `TaskEnvelope` messages from SQS, runs an LLM agent in a tool-call loop against a GitHub issue, and writes memory back to S3 on completion.

## System Architecture

wyc6k-task-runner is the agent runtime of the **WYC6k** multi-tenant agent harness. See [weyucou/wyc6k-spec](https://github.com/weyucou/wyc6k-spec) for the full system architecture, and [ARCHITECTURE.md](ARCHITECTURE.md) for wyc6k-task-runner internals.

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/weyucou/wyc6k-task-runner.git
cd wyc6k-task-runner
uv sync

# 2. Start LocalStack (SQS/S3)
docker compose up -d

# 3. Set required environment variables
export SQS_QUEUE_URL=http://localhost:4566/000000000000/tasks
export AWS_DEFAULT_REGION=us-east-1
export ANTHROPIC_API_KEY=your-key-here

# 4. Start the worker
python -m marvin
```

## Local Docker run

Runs real tasks in the production agent-worker image and `entrypoint.py`, launched with `TASK_ENVELOPE_JSON` exactly as ECS does. The launcher (`python -m marvin.launchers`) polls SQS and runs `docker run --rm -e TASK_ENVELOPE_JSON ... weyucou/agent-worker:local` per envelope, the local equivalent of `ecs:RunTask`. It deletes the SQS message only when the container exits `0`, which `entrypoint.py` does only when the run succeeded. Exit `1` (the run failed: `llm_error`, `step_limit`, `output_limit` or an exception) or `2` (setup failure) leaves it for redelivery (or the DLQ).

The envelope's `max_tool_iterations` must be `1..200` (default 10; [step limit](ARCHITECTURE.md#agentrunner)). For a value outside it, the launcher logs the error and starts no container, and `entrypoint.py` exits `2`.

### Setup and run on Ubuntu Linux

Only step 1 is Ubuntu-specific; steps 2–5 work on any OS with Docker Engine, the compose plugin and AWS CLI v2. Steps 2–5 were tested end to end on Ubuntu 24.04 LTS; step 1 uses the commands from the official Docker, uv and AWS CLI install guides.

**1. Install the prerequisites** (once per machine)

```bash
# Docker Engine + compose plugin, from Docker's apt repository
sudo apt update
sudo apt install -y ca-certificates curl git unzip
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# Run docker without sudo. Group changes apply to new logins: log out and back in,
# or use `newgrp` to start a shell that has the group now
sudo usermod -aG docker $USER
newgrp docker
docker run --rm hello-world

# uv (tests, and the launcher on the host); open a new shell afterwards so uv is on PATH
curl -LsSf https://astral.sh/uv/install.sh | sh

# AWS CLI v2 (x86_64 or aarch64)
curl "https://awscli.amazonaws.com/awscli-exe-linux-$(uname -m).zip" -o awscliv2.zip
unzip -q awscliv2.zip
sudo ./aws/install
aws --version
```

Docker from Ubuntu's own packages (`docker.io`, `docker-compose-v2`, `docker-buildx`) also works: skip the Docker block, but still join the `docker` group.

**2. Clone and build the images**

```bash
git clone https://github.com/weyucou/wyc6k-task-runner.git
cd wyc6k-task-runner
docker compose --profile local-runner build  # weyucou/agent-worker:local and the launcher image
```

**3. Start LocalStack and the launcher**

```bash
export ANTHROPIC_API_KEY=your-key-here  # forwarded to the agent container by name, never in argv
export GITHUB_TOKEN=your-token  # required: the agent container clones the envelope's repository with it
docker compose --profile local-runner up -d  # plain `docker compose up -d` starts only LocalStack
until curl -fs http://localhost:4566/_localstack/health > /dev/null; do sleep 1; done  # wait for LocalStack
```

Until step 4 creates the queue, the launcher logs `SQS call failed; retrying` every `POLL_INTERVAL_SECONDS`. If `up` fails with `port is already allocated`, another container (often another project's LocalStack) holds port 4566; stop it first.

**4. Run a test task**

```bash
# Create the queue and the customer context in LocalStack
export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_DEFAULT_REGION=us-east-1
aws --endpoint-url http://localhost:4566 sqs create-queue --queue-name tasks
aws --endpoint-url http://localhost:4566 s3 mb s3://local-context
echo "# Local customer" | aws --endpoint-url http://localhost:4566 s3 cp - s3://local-context/customers/cust-001/CLAUDE.md

# Enqueue a test envelope (v1 contract). The agent runs in a clone of `repository`, on a work branch
# named after the issue's title, so name a repository GITHUB_TOKEN can read and one of its issues.
# The tools are off, so nothing is pushed
export REPOSITORY=your-org/your-repo ISSUE=1
cat > envelope.json <<EOF
{
  "schema_version": 1,
  "task_id": "local-001",
  "customer_id": "cust-001",
  "task_source_id": 1,
  "repository": "$REPOSITORY",
  "issue_url": "https://github.com/$REPOSITORY/issues/$ISSUE",
  "action": "develop",
  "agent": {"provider": "anthropic", "model_name": "claude-sonnet-5-5", "tool_profile": "minimal"},
  "context_s3_prefix": "s3://local-context/customers/cust-001/projects/demo/",
  "user_message": "Reply with one short sentence.",
  "enable_tools": false
}
EOF
aws --endpoint-url http://localhost:4566 sqs send-message \
  --queue-url http://localhost:4566/000000000000/tasks --message-body file://envelope.json

# Follow the launcher (agent logs are interleaved) until it logs "Task launched; message deleted".
# Ctrl-C here stops following the logs; the launcher keeps running.
docker compose logs -f launcher

# The agent's reply is in today's (UTC) memory entry
aws --endpoint-url http://localhost:4566 s3 ls --recursive s3://local-context/customers/cust-001/projects/demo/memory/
aws --endpoint-url http://localhost:4566 s3 cp \
  "s3://local-context/customers/cust-001/projects/demo/memory/$(date -u +%Y/%Y-%m-%d).md" -
```

**5. Stop everything**

```bash
docker compose --profile local-runner down
```

### Other ways to run

**Launcher on the host** (LocalStack from `docker compose up -d`, image from `docker build -t weyucou/agent-worker:local .`):

```bash
export SQS_QUEUE_URL=http://localhost:4566/000000000000/tasks
export SQS_ENDPOINT_URL=http://localhost:4566  # launcher -> LocalStack
export S3_ENDPOINT_URL=http://localstack:4566  # agent container -> LocalStack on the compose network
export DOCKER_NETWORK=wade_default AGENT_WORKER_IMAGE=weyucou/agent-worker:local
export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_DEFAULT_REGION=us-east-1
uv run python -m marvin.launchers
```

Ctrl-C stops this launcher **and interrupts the running agent**. The terminal sends SIGINT to the whole foreground process group, which includes the `docker run` child, and `docker run` forwards it to the container. The agent exits non-zero, so its message is left and redelivered once its visibility timeout expires. To let a running task finish first, send SIGTERM to the launcher process alone (`kill <pid>`): it exits after the container does.

**Real AWS**: unset `SQS_ENDPOINT_URL` / `S3_ENDPOINT_URL`, point `SQS_QUEUE_URL` at the real queue, and either export `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`, or set `AWS_PROFILE` plus `DOCKER_AWS_CONFIG_DIR=~/.aws` (mounted read-only at `/root/.aws`; for SSO profiles run `aws sso login` first, since the container cannot save refreshed tokens). Docker has no ECS task role, so these credentials are what the agent uses.

**ECS**: `COMPUTE_BACKEND=ecs` issues `ecs.run_task` with the same `TASK_ENVELOPE_JSON` override instead of `docker run` (see [ARCHITECTURE.md](ARCHITECTURE.md#launcher-flow-marvinlaunchers)).

### Launcher settings

| Variable | Default | Purpose |
|----------|---------|---------|
| `COMPUTE_BACKEND` | `docker` | `docker` (local `docker run`) or `ecs` (`ecs:RunTask`); any other value exits with code `2` |
| `SQS_QUEUE_URL` | — | **Required.** Queue to poll |
| `SQS_ENDPOINT_URL` | — | LocalStack override for the launcher's SQS client |
| `VISIBILITY_TIMEOUT` | `300` | Seconds; the docker backend re-extends it every `VISIBILITY_TIMEOUT/2` while a container runs |
| `MAX_MESSAGES` | `1` | Messages per receive. Envelopes run one at a time; keep `1` for `docker` (higher values log a warning at startup) |
| `POLL_INTERVAL_SECONDS` | `5` | Back-off after an SQS error |
| `AGENT_WORKER_IMAGE` | `weyucou/agent-worker:latest` | Image to run (compose sets `weyucou/agent-worker:local`) |
| `DOCKER_NETWORK` | — | `docker run --network`, e.g. `wade_default` to reach `localstack:4566` |
| `DOCKER_AWS_CONFIG_DIR` | — | Host dir mounted read-only at `/root/.aws`, for `AWS_PROFILE` |
| `DOCKER_ENV_PASSTHROUGH` | — | Extra comma-separated env var names to forward to the container |
| `ECS_CLUSTER`, `ECS_TASK_DEFINITION` | — | Required for `ecs` |
| `ECS_SUBNETS`, `ECS_SECURITY_GROUPS` | — | Required for `ecs`; comma-separated (awsvpc) |
| `ECS_ASSIGN_PUBLIC_IP` | `DISABLED` | `ENABLED` or `DISABLED` |
| `ECS_CONTAINER_NAME` | `agent-worker` | Container that receives the override |

The docker backend always forwards `TASK_ENVELOPE_JSON` and `CUSTOMER_ID`, plus these when set: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_PROFILE`, `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL`, `SECRETS_MANAGER_ENDPOINT_URL`, `ANTHROPIC_API_KEY`, `GITHUB_TOKEN`, `ENVIRONMENT` (`marvin/launchers/docker.py`).

### LLM retry settings

The agent worker reads these. It retries an LLM call only on a transient error (overload, rate limit, dropped connection); see [ARCHITECTURE.md](ARCHITECTURE.md#errors-and-retries).

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_MAX_RETRIES` | `4` | Retries per LLM call; `0` turns them off |
| `LLM_RETRY_BASE_DELAY_SECONDS` | `2` | Delay before the first retry; doubles with each retry |
| `LLM_RETRY_MAX_DELAY_SECONDS` | `10` | Cap on that delay |
| `LLM_RETRY_AFTER_MAX_SECONDS` | `60` | Longest server-requested delay (`retry-after`) to wait for; a longer one fails the call |

The docker launcher forwards them only when `DOCKER_ENV_PASSTHROUGH` names them.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/) package manager
- Docker Engine with the compose plugin (LocalStack, local Docker run)
- AWS CLI v2 (local Docker run)
- ripgrep (`rg`): the `grep` and `glob` tools and their tests

Install commands for Ubuntu: [Setup and run on Ubuntu Linux](#setup-and-run-on-ubuntu-linux).

## Available Tools

All tools inherit from `BaseTool` (`marvin/tools/base.py`) and are registered via `register_builtin_tools()`. `REGISTERED_TOOLS` in `tests/test_tools.py` pins the registered names: update it and these tables together.

### Tool output cap

Every tool result the model sees is capped at `MARVIN_TOOL_OUTPUT_MAX_LINES` lines (default 2,000) and `MARVIN_TOOL_OUTPUT_MAX_BYTES` UTF-8 bytes (default 51,200), notice included (`marvin/tools/truncate.py`). Set them in the agent-worker's environment: the ECS task definition, or `DOCKER_ENV_PASSTHROUGH` for the docker launcher. Over the cap:

- `read` keeps the head and ends with `[Showing lines A-B of N. Use offset=B+1 to continue.]`. It reads line by line, and lines over 2,000 characters are cut.
- `exec` and `process` keep the tail, in bounded memory. stdout and stderr come back as one stream.
- Every other tool keeps the head. `web_fetch` and `browser_fetch` read at most 5 MiB of a response body.

The notice states how much is shown and how much exists, for example `[Showing last 1997 of 100000 lines (11983 of 588895 bytes). Full output saved to /tmp/marvin-spill-3fed2bnc/exec-1.log]` after `exec` runs `seq 1 100000`. Spill files go to a per-run directory (`$TMPDIR/marvin-spill-*`, owner-only) that is created on first use and deleted when the run ends; `read` has no spill file, since the file is already on disk. A failed call's `Error:` message stays last: it keeps up to half of the cap, and the output is cut to the room left.

### Core Tools (`marvin/tools/builtin.py`)

| Tool | Name | Description |
|------|------|-------------|
| `DateTimeTool` | `get_datetime` | Current date/time in any timezone |
| `CalculatorTool` | `calculator` | Arithmetic (`+ - * / // % **`) parsed with `ast`; input length, exponents and result size are capped |
| `WebSearchTool` | `web_search` | Web search via [zaatar-search-api](https://github.com/monkut/zaatar-search-api) (`ZAATAR_SEARCH_API_URL`) |
| `BrowserTool` | `browser_fetch` | Fetch a web page's raw content |
| `MemoryStoreTool` | `memory_store` | Store a value under a key for the rest of the run |
| `MemoryRetrieveTool` | `memory_retrieve` | Read a value `memory_store` stored in the same run |
| `MemorySearchTool` | `memory_search` | Returns empty in stateless mode |

### Coding Tools (`marvin/tools/coding.py`)

| Tool | Name | `require_approval` | Description |
|------|------|-------------------|-------------|
| `ReadTool` | `read` | No | Read file contents with optional line range |
| `WriteTool` | `write` | Yes | Write/overwrite a file |
| `EditTool` | `edit` | Yes | Targeted unique-string replacement in a file |
| `ApplyPatchTool` | `apply_patch` | Yes | Apply a unified diff via the `patch` CLI (`patch -p1` in the working directory) |
| `GrepTool` | `grep` | No | Search file contents by regular expression via ripgrep; `path:line: text` per match |
| `GlobTool` | `glob` | No | Find files by glob pattern via ripgrep |
| `ExecTool` | `exec` | Yes | Run shell commands (includes `gh` CLI for GitHub) |
| `ProcessTool` | `process` | Yes | Manage long-running background shell sessions |
| `WebFetchTool` | `web_fetch` | No | Fetch URL content as plain text |
| `GitHubIssueTool` | `github_issue` | No | View, comment on, label or close an issue via `gh` |
| `GitHubPRTool` | `github_pr` | No | Create, view or update a pull request via `gh` |

`grep` and `glob` run `rg` with a 30 s timeout and return up to `limit` results (default 100), noting when they cut the list; `grep` cuts lines at 500 characters. Both skip `.git` and whatever `.gitignore` excludes, even when `include` or the glob names it; hidden files are included.

### Tool Profiles

An agent's allowed tools are its `tool_profile`'s tools, plus `tools_allow`, minus `tools_deny` (`AgentConfig.get_allowed_tools`, `marvin/models.py`). Names that are not registered are ignored.

| Profile | Tools |
|---------|-------|
| `minimal` | None |
| `coding` | `apply_patch`, `browser_fetch`, `edit`, `exec`, `github_issue`, `github_pr`, `glob`, `grep`, `memory_retrieve`, `memory_search`, `memory_store`, `process`, `read`, `web_fetch`, `web_search`, `write` |
| `messaging` | None. It matches names starting with `send`, `message`, `notify`, `email`, `slack` or `telegram`; no registered tool has one |
| `full` (default) | All registered tools |

### Tool enforcement

`AgentRunner` (`marvin/runner.py`) computes the allowed tools once per run.

- **Tool list**: only allowed tools are sent to the model. With none (`minimal`), the model is called without tools.
- **Tool calls**: `ToolPolicy` (`marvin/tools/policy.py`), the `before_tool_call` hook of `run_tool_loop()`, rejects a call to any other tool. The tool does not run; the model receives `Error: Tool '<name>' is not available to this agent (profile: <profile>). Available tools: <names>.`
- **Caller hook**: `AgentRunner(before_tool_call=...)` runs next, for allowed calls only. A returned string rejects the call; the model receives `Error: <reason>`.
- **`require_approval`**: every run is unattended, so nobody can approve a call. An allowed tool marked `require_approval` runs, and each call is logged: `auto-approved <name> (unattended run)`. To keep an agent from using such a tool, list it in `tools_deny`.
- **URLs**: `web_fetch` and `browser_fetch` open URLs through `safe_urlopen` (`marvin/tools/urls.py`). It accepts `http` and `https` only, and refuses a host that resolves to a loopback, link-local (`169.254.0.0/16`, which holds EC2 IMDS and ECS task metadata; `fe80::/10`) or unspecified address, or to `fd00:ec2::254` (IMDS over IPv6). It checks each redirect target the same way. Private (RFC 1918) addresses are allowed.

Not enforced:

- `exec` and `process` run any command as root (the agent-worker image sets no `USER`), with the worker's full environment, including `GITHUB_TOKEN` and AWS credentials. They reach any address, metadata endpoints included.
- No path restriction: file tools read and write, and `grep` and `glob` search, any path the process can.
- DNS rebinding: the URL check resolves the host, then the HTTP client resolves it again to connect.
- Tool output is not redacted.

### Step limit

After the envelope's `max_tool_iterations` LLM calls (`1..200`, default 10; a [retry](#llm-retry-settings) does not count) without a final answer, the loop (`marvin/loop.py`) makes one more call, for a hand-off summary:

- It appends `STEP_LIMIT_PROMPT`, which asks for the completed work, the remaining work and the state of the workspace (branches, uncommitted changes, open PRs).
- It keeps the tool definitions and sets tool choice to none, so the model replies in text. Ollama has no tool choice, so it is sent no tools. A tool call in the reply is not run.
- The run fails with `step_limit`: `entrypoint.py` exits `1` and writes the hand-off to the memory entry as the partial output.

### Required Environment Variables

| Variable | Required By | Description |
|----------|-------------|-------------|
| `SQS_QUEUE_URL` | worker | SQS queue URL to poll for tasks |
| `SQS_WAIT_TIME_SECONDS` | worker | Long-poll wait per receive call (default `20`) |
| `ZAATAR_SEARCH_API_URL` | `web_search` | Base URL of a deployed [zaatar-search-api](https://github.com/monkut/zaatar-search-api) instance (e.g. `http://localhost:5000`) |
| `GITHUB_TOKEN` | `github_issue`, `github_pr` | Used when the envelope has no `github_token_secret_id` |
| `ANTHROPIC_API_KEY` | `anthropic` provider | Used when the envelope has no `anthropic_api_key_secret_id`; ignored for other providers, whose SDKs read their own environment variables |
| `MEMORY_RECENT_ENTRIES` | context | Newest memory files read from S3 per task (default `7`) |
| `MEMORY_CONTEXT_MAX_CHARS` | context | Character budget for `MEMORY.md` plus the recent memory entries in the system prompt (default `20000`) |
| `MARVIN_TOOL_OUTPUT_MAX_LINES` | all tools | Most lines of a tool result the model sees (default `2000`, min `10`). See [Tool output cap](#tool-output-cap) |
| `MARVIN_TOOL_OUTPUT_MAX_BYTES` | all tools | Most UTF-8 bytes of a tool result the model sees (default `51200`, min `1024`). A bad value fails at startup |

### Runtime CLIs

The agent-worker image (`Dockerfile`) installs the CLIs the tools shell out to:

| CLI | Used by |
|-----|---------|
| `patch` | `apply_patch` |
| `gh` | `github_issue`, `github_pr` |
| `git` | `exec` (repository operations) |
| ripgrep (`rg`) | `grep`, `glob`; locally `sudo apt install ripgrep` |

Smoke check after building the image:

```bash
docker run --rm --entrypoint sh weyucou/agent-worker:local -c 'patch --version && gh --version && git --version && rg --version'
```

## Development

### Run Tests

```bash
uv run poe test                  # everything
uv run pytest tests/integration  # end-to-end pipeline only
```

`tests/integration/` walks a `TaskEnvelope` through the whole pipeline — SQS
delivery, compute routing, the agent's tool calls against a GitHub issue, and
the daily memory file written back to S3. AWS is served in-process by
[moto](https://docs.getmoto.org/) (`@mock_aws()`), so no Docker daemon,
LocalStack container or network access is required. The two external
boundaries are stubbed: the model, behind an OpenAI-compatible endpoint the real
client talks to, and GitHub, behind a recording `gh` stand-in on `PATH` plus a
local bare repository for the runtime's clone and branch steps.

### Run Linter

```bash
uv run poe check
```

### Run Type Checker

```bash
uv run pyright
```

## Project Structure

```
wyc6k-task-runner/
├── marvin/                 # Stateless SQS worker
│   ├── launchers/          # SQS → one agent-worker container per envelope (docker | ecs)
│   ├── llm/                # LLM clients (Anthropic, Gemini, OpenAI, Ollama)
│   ├── tools/              # Tool base classes, registry, built-in and coding tools
│   ├── models.py           # Pydantic models (TaskEnvelope, AgentSpec, AgentConfig)
│   ├── runner.py           # AgentRunner — prompt, tools, rate limit; runs the loop
│   ├── loop.py             # run_tool_loop — the tool-call loop for every provider
│   ├── worker.py           # SQS consumer entry point
│   ├── context.py          # ContextBundleService — reads from S3
│   └── rate_limiter.py     # Thread-safe sliding-window rate limiter
├── tests/                  # pytest tests
│   └── integration/        # end-to-end pipeline tests (moto)
├── entrypoint.py           # One-shot Fargate entrypoint (agent-worker image)
├── Dockerfile              # agent-worker image (built by CI)
├── Dockerfile.launcher     # Launcher image (`local-runner` compose profile)
├── docker-compose.yaml     # LocalStack (SQS/S3); `local-runner` profile adds the launcher
└── pyproject.toml          # Project dependencies
```

## License

See [LICENSE](LICENSE) file.
