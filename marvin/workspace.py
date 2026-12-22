# Copyright (c) 2026 MNKT
"""Per-run workspace: a clone of the envelope's repository, with credentials and git identity configured, and the
branch the agent works on checked out.

The token reaches git and gh only as GH_TOKEN in the child environment; git asks the `gh auth git-credential`
helper for it. It is never in a URL, argv, `.git/config` or the prompt, and WorkspaceError messages have it
replaced by [REDACTED].
"""

import os
import re
import shlex
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from marvin.models import TaskAction, TaskEnvelope

DEFAULT_WORKSPACE_ROOT = "/workspace"  # WORKSPACE_ROOT overrides it
_CREDENTIAL_HELPER = "!gh auth git-credential"
_COMMAND_TIMEOUT_SECONDS = 600
_TITLE_PREFIX = re.compile(r"(\w+)(?:\([^)]*\))?!?:\s*")  # `type:`, `type(scope):`, `type!:`
_BRANCH_TYPES = {"bug": "fix", "fix": "fix", "chore": "chore", "ci": "chore", "docs": "chore", "refactor": "chore"}
_BRANCH_WORDS = 4


class WorkspaceError(RuntimeError):
    """A clone or branch step failed. The message never contains the token."""


@dataclass(frozen=True)
class Workspace:
    """The clone the agent runs in, and the branch checkout_branch() checked out in it."""

    path: Path
    repository: str
    login: str  # the token's GitHub user; the clone commits as this user
    branch: str = ""  # the work branch (develop) or the PR head's local branch (review)
    default_branch: str = ""  # develop: the branch a new work branch starts from
    pr_number: int | None = None  # review: the PR checked out


class _GitHubUser(BaseModel):
    """The fields of `gh api user` the git identity is built from."""

    login: str
    id: int


class _Issue(BaseModel):
    """`gh issue view --json title`."""

    title: str


class _Owner(BaseModel):
    login: str


class _Repository(BaseModel):
    name: str
    owner: _Owner


class _PullRequestReference(BaseModel):
    number: int
    repository: _Repository


class _ClosingPullRequests(BaseModel):
    """`gh issue view --json closedByPullRequestsReferences`: the PRs that close the issue, merged ones included."""

    references: list[_PullRequestReference] = Field(alias="closedByPullRequestsReferences")


class _PullRequest(BaseModel):
    """`gh pr view --json state`."""

    state: str  # OPEN, CLOSED or MERGED


def _scrub(message: str, token: str) -> str:
    # Guarded: str.replace("", ...) would put the marker between every character.
    return message.replace(token, "[REDACTED]") if token else message


def _run(argv: list[str], cwd: Path | None, token: str) -> str:
    """Run one git or gh command with the token as GH_TOKEN, and return its stdout.

    Raises WorkspaceError when the command cannot start, times out or exits non-zero. GIT_TERMINAL_PROMPT=0
    makes an auth failure fail at once instead of waiting on a prompt.
    """
    env = {**os.environ, "GH_TOKEN": token, "GIT_TERMINAL_PROMPT": "0"}
    try:
        result = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkspaceError(_scrub(f"{shlex.join(argv)} failed: {exc}", token)) from exc
    if result.returncode != 0:
        raise WorkspaceError(_scrub(f"{shlex.join(argv)} failed: {result.stderr.strip()}", token))
    return result.stdout


def _gh_json[Model: BaseModel](model: type[Model], argv: list[str], cwd: Path, token: str) -> Model:
    """Run a `gh … --json` command through _run and parse its stdout as `model`."""
    output = _run(argv, cwd, token)
    try:
        return model.model_validate_json(output)
    except ValidationError:
        raise WorkspaceError(f"{shlex.join(argv)} returned unexpected JSON") from None


def branch_name(issue_number: int, title: str) -> str:
    """The work branch `<type>/<issue-number>-<short-description>` for an issue title.

    `<type>` comes from the title's conventional prefix (`fix:`, `fix(api)!:`): `bug`/`fix` → `fix`,
    `chore`/`ci`/`docs`/`refactor` → `chore`, anything else or no prefix → `feature`. `<short-description>` is
    the first 4 words after it, folded to ASCII and split on anything outside `[a-z0-9]`, or `issue` when none are
    left. The title is untrusted: only those words reach the name.
    """
    prefix = _TITLE_PREFIX.match(title)
    branch_type = _BRANCH_TYPES.get(prefix[1].lower(), "feature") if prefix else "feature"
    rest = title[prefix.end() :] if prefix else title
    ascii_rest = unicodedata.normalize("NFKD", rest).encode("ascii", "ignore").decode("ascii")
    words = re.findall(r"[a-z0-9]+", ascii_rest.lower())[:_BRANCH_WORDS]
    return f"{branch_type}/{issue_number}-{'-'.join(words) or 'issue'}"


def clone(envelope: TaskEnvelope, token: str, root: Path | None = None) -> Workspace:
    """Clone the envelope's repository into `<run dir>/<name>`, the run dir new under the workspace root.

    `root` defaults to WORKSPACE_ROOT, read at call time. The `gh auth git-credential` helper and the token
    user's identity are written to the clone's `.git/config` only, so the agent's git and gh commands need no
    setup. Raises WorkspaceError on any failure.
    """
    if not token:
        raise WorkspaceError(f"GitHub token required to clone {envelope.repository}")
    root = (root or Path(os.getenv("WORKSPACE_ROOT") or DEFAULT_WORKSPACE_ROOT)).resolve()

    # Before anything is written, so a bad token leaves nothing behind.
    try:
        user = _GitHubUser.model_validate_json(_run(["gh", "api", "user"], None, token))
    except ValidationError:
        raise WorkspaceError("gh api user returned no login and id") from None

    try:
        run_dir = Path(tempfile.mkdtemp(dir=root))
    except OSError as exc:
        raise WorkspaceError(f"cannot create a run directory under {root}: {exc}") from exc
    dest = (run_dir / envelope.repository.split("/", 1)[1]).resolve()
    # Backstop for the envelope's `.`/`..` check. `owner/..` resolves to the root itself, which
    # is_relative_to accepts.
    if dest == root or not dest.is_relative_to(root):
        raise WorkspaceError(f"clone destination {dest} is not inside the workspace root {root}")

    _run(
        [
            "git",
            "-c",
            "credential.helper=",
            "-c",
            f"credential.helper={_CREDENTIAL_HELPER}",
            "clone",
            "--filter=blob:none",
            f"https://github.com/{envelope.repository}.git",
            str(dest),
        ],
        None,
        token,
    )
    # The empty entry resets helpers inherited from the system or global config, as `-c` did for the clone.
    for helper in ("", _CREDENTIAL_HELPER):
        _run(["git", "config", "--local", "--add", "credential.helper", helper], dest, token)
    _run(["git", "config", "--local", "user.name", user.login], dest, token)
    _run(["git", "config", "--local", "user.email", f"{user.id}+{user.login}@users.noreply.github.com"], dest, token)
    return Workspace(path=dest, repository=envelope.repository, login=user.login)


def checkout_branch(workspace: Workspace, envelope: TaskEnvelope, token: str) -> Workspace:
    """Check out the branch the agent works on in the clone, and return the workspace with it set.

    develop: the issue's work branch, from branch_name(). review: the head of the PR that a `/pull/<n>` URL names,
    or that an `/issues/<n>` URL resolves to. Raises WorkspaceError on any failure.
    """
    _, kind, number = envelope.issue_url.rsplit("/", 2)  # the envelope matched it: .../issues/<n> or .../pull/<n>
    if envelope.action == TaskAction.REVIEW:
        pr_number = int(number) if kind == "pull" else _open_pr_closing(int(number), workspace, token)
        return _check_out_pr(workspace, pr_number, token)
    return _switch_to_work_branch(workspace, int(number), token)


def _switch_to_work_branch(workspace: Workspace, issue_number: int, token: str) -> Workspace:
    """Switch to the issue's work branch, created from the default branch unless origin already has it.

    An existing branch is reused, so a redelivered task continues the earlier run's work.
    """
    issue = _gh_json(
        _Issue,
        ["gh", "issue", "view", str(issue_number), "--repo", workspace.repository, "--json", "title"],
        workspace.path,
        token,
    )
    branch = branch_name(issue_number, issue.title)
    # clone() set origin/HEAD to the remote's default branch, and has just fetched every branch.
    origin_head = _run(["git", "symbolic-ref", "--short", "refs/remotes/origin/HEAD"], workspace.path, token)
    default_branch = origin_head.strip().removeprefix("origin/")
    # Prints nothing, and exits 0, when origin lacks the branch. The name holds no glob characters for --list.
    if _run(["git", "branch", "--remotes", "--list", f"origin/{branch}"], workspace.path, token).strip():
        _run(["git", "switch", branch], workspace.path, token)  # creates the branch tracking origin/<branch>
    else:
        # --no-track: with origin/<default> as its upstream, a plain `git push` would target the default branch.
        _run(["git", "switch", "--no-track", "-c", branch, f"origin/{default_branch}"], workspace.path, token)
    return replace(workspace, branch=branch, default_branch=default_branch)


def _open_pr_closing(issue_number: int, workspace: Workspace, token: str) -> int:
    """The one open PR of the repository that closes the issue. Raises WorkspaceError unless there is exactly one.

    closedByPullRequestsReferences has no state and lists merged PRs too, so each PR's state is read on its own.
    """
    repository = workspace.repository
    linked = _gh_json(
        _ClosingPullRequests,
        ["gh", "issue", "view", str(issue_number), "--repo", repository, "--json", "closedByPullRequestsReferences"],
        workspace.path,
        token,
    )
    open_prs: list[int] = []
    for ref in linked.references:
        if f"{ref.repository.owner.login}/{ref.repository.name}".lower() != repository.lower():
            continue  # another repository's PR: here, its number would name a different PR
        argv = ["gh", "pr", "view", str(ref.number), "--repo", repository, "--json", "state"]
        if _gh_json(_PullRequest, argv, workspace.path, token).state == "OPEN":
            open_prs.append(ref.number)
    if len(open_prs) != 1:
        listed = f" ({', '.join(f'#{number}' for number in open_prs)})" if open_prs else ""
        raise WorkspaceError(
            f"issue #{issue_number} has {len(open_prs)} open PRs that close it{listed}; a review needs exactly 1"
        )
    return open_prs[0]


def _check_out_pr(workspace: Workspace, pr_number: int, token: str) -> Workspace:
    """Check out the PR's head with `gh pr checkout`."""
    _run(["gh", "pr", "checkout", str(pr_number), "--repo", workspace.repository], workspace.path, token)
    # gh names the local branch: for a fork's PR it can differ from the name of the head branch.
    branch = _run(["git", "branch", "--show-current"], workspace.path, token).strip()
    return replace(workspace, branch=branch, pr_number=pr_number)
