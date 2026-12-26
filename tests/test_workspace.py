# Copyright (c) 2026 MNKT
"""Tests for marvin.workspace — the per-run clone of the envelope's repository, and the branch checked out in it.

No network: `fake_remote` (tests/conftest.py) serves github.com from local bare repositories, and a `gh` stub on
PATH answers `gh api user` and the branch step's issue and PR lookups.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import entrypoint
from marvin import workspace as workspace_module
from marvin.loop import LoopResult, RunOutcome
from marvin.models import TaskEnvelope
from marvin.workspace import Workspace, WorkspaceError, branch_name, checkout_branch, clone
from tests.conftest import FakeRemote
from tests.fake_llm import fake_text

REPOSITORY = "acme-corp/billing-api"
TOKEN = "workspace-github-token-not-a-real-credential"
LOGIN = "sandbox-bot"
USER_ID = 1234
ISSUE_TITLE = "feat: export invoices as CSV files"
WORK_BRANCH = "feature/42-export-invoices-as-csv"  # branch_name(42, ISSUE_TITLE)
PR_HEAD = "feature/csv-export"  # a PR's head branch: named by whoever opened the PR, not by the title

# `gh` stand-in: records each call with the GH_TOKEN it ran with, and answers from the GitHub state that
# `GhStub.set()` writes: `api user`, the issue's title and closing PRs, a PR's state, and `pr checkout`, which
# switches its cwd to the PR's head branch as gh does. Any other call fails. The command named in GH_STUB_FAIL
# (e.g. `api user`) fails and echoes the token to stderr, as a careless CLI might.
_GH_STUB_SOURCE = '''#!{python}
"""Recording stand-in for the `gh` CLI."""

import json
import os
import pathlib
import subprocess
import sys

argv = sys.argv[1:]
token = os.environ.get("GH_TOKEN", "")
record = json.dumps(dict(argv=argv, gh_token=token))
with pathlib.Path({record_path!r}).open("a", encoding="utf-8") as handle:
    handle.write(record + "\\n")
github = json.loads(pathlib.Path({state_path!r}).read_text(encoding="utf-8"))

if " ".join(argv[:2]) == os.environ.get("GH_STUB_FAIL"):
    sys.stderr.write("HTTP 401: Bad credentials: " + token + "\\n")
    sys.exit(1)
if argv == ["api", "user"]:
    sys.stdout.write(json.dumps(dict(login={login!r}, id={user_id})) + "\\n")
elif argv[:2] == ["issue", "view"] and argv[-2:] == ["--json", "title"]:
    sys.stdout.write(json.dumps(dict(title=github["title"])) + "\\n")
elif argv[:2] == ["issue", "view"] and argv[-2:] == ["--json", "closedByPullRequestsReferences"]:
    sys.stdout.write(json.dumps(dict(closedByPullRequestsReferences=github["linked"])) + "\\n")
elif argv[:2] == ["pr", "view"] and argv[-2:] == ["--json", "state"]:
    sys.stdout.write(json.dumps(dict(state=github["prs"][argv[2]]["state"])) + "\\n")
elif argv[:2] == ["pr", "checkout"]:
    subprocess.run(["git", "switch", github["prs"][argv[2]]["head"]], check=True)
else:
    sys.exit("gh stub: unexpected call: " + " ".join(argv))
'''


class GhStub:
    """Sets the GitHub state the `gh` stub answers from, and reads back the calls it recorded."""

    def __init__(self, record_path: Path, state_path: Path) -> None:
        self._record_path = record_path
        self._state_path = state_path
        self.set()

    def set(
        self,
        *,
        title: str = ISSUE_TITLE,
        linked: list[dict[str, Any]] | None = None,
        prs: dict[int, tuple[str, str]] | None = None,
    ) -> None:
        """The issue's title, its closing-PR references (`_closing_pr()`), and each PR's (state, head branch)."""
        state = {
            "title": title,
            "linked": linked or [],
            "prs": {str(number): {"state": pr_state, "head": head} for number, (pr_state, head) in (prs or {}).items()},
        }
        self._state_path.write_text(json.dumps(state), encoding="utf-8")

    @property
    def calls(self) -> list[dict[str, Any]]:
        if not self._record_path.exists():
            return []
        return [json.loads(line) for line in self._record_path.read_text(encoding="utf-8").splitlines()]

    @property
    def argvs(self) -> list[list[str]]:
        """The argv of each call after the clone's `api user`."""
        return [call["argv"] for call in self.calls if call["argv"] != ["api", "user"]]


@pytest.fixture(autouse=True)
def gh(tmp_path, monkeypatch) -> GhStub:
    """Put the recording `gh` stand-in at the front of PATH, so no test here can reach the real `gh`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record_path = tmp_path / "gh-calls.jsonl"
    state_path = tmp_path / "gh-github.json"
    stub = bin_dir / "gh"
    stub.write_text(
        _GH_STUB_SOURCE.format(
            python=sys.executable,
            record_path=str(record_path),
            state_path=str(state_path),
            login=LOGIN,
            user_id=USER_ID,
        ),
        encoding="utf-8",
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("GH_STUB_FAIL", raising=False)
    return GhStub(record_path, state_path)


def _closing_pr(number: int, repository: str = REPOSITORY) -> dict[str, Any]:
    """One `closedByPullRequestsReferences` entry, shaped as `gh issue view --json` returns it."""
    owner, name = repository.split("/")
    return {
        "id": f"PR_{number}",
        "number": number,
        "repository": {"id": "R_1", "name": name, "owner": {"id": "O_1", "login": owner}},
        "url": f"https://github.com/{repository}/pull/{number}",
    }


@pytest.fixture
def remote(fake_remote) -> FakeRemote:
    """The fake remote, serving REPOSITORY."""
    fake_remote.add(REPOSITORY)
    return fake_remote


def _envelope_dict(repository: str = REPOSITORY, **kwargs: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "task_id": "task-001",
        "customer_id": "cust-001",
        "task_source_id": 12,
        "repository": repository,
        "issue_url": f"https://github.com/{repository}/issues/42",
        "action": "develop",
        "agent": {"provider": "anthropic", "model_name": "claude-sonnet-5-5", "tool_profile": "coding"},
        "context_s3_prefix": "s3://bucket/customers/cust-001/projects/billing-api/",
        **kwargs,
    }


def _envelope(repository: str = REPOSITORY, **kwargs: Any) -> TaskEnvelope:
    return TaskEnvelope.model_validate(_envelope_dict(repository, **kwargs))


def _local_config(repo: Path, *args: str) -> list[str]:
    """Values from the clone's own `.git/config`."""
    result = subprocess.run(["git", "config", "--local", *args], cwd=repo, check=True, capture_output=True, text=True)
    return result.stdout.splitlines()


def _git_out(repo: Path, *args: str) -> str:
    """The stdout of a git command run in `repo`, stripped."""
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _upstream(repo: Path, branch: str) -> str:
    """The upstream of a local branch, empty when it has none."""
    return _git_out(repo, "for-each-ref", "--format=%(upstream)", f"refs/heads/{branch}")


def _checked_out(envelope: TaskEnvelope) -> Workspace:
    """Clone the envelope's repository, then check out its branch."""
    return checkout_branch(clone(envelope, TOKEN), envelope, TOKEN)


class TestClone:
    def test_clones_into_its_own_directory_under_the_root(self, remote) -> None:
        workspace = clone(_envelope(), TOKEN)
        assert workspace == Workspace(path=workspace.path, repository=REPOSITORY, login=LOGIN)
        assert workspace.path.name == "billing-api"
        assert workspace.path.parent.parent == remote.workspace_root.resolve()
        assert (workspace.path / ".git").is_dir()
        assert (workspace.path / "README.md").read_text(encoding="utf-8") == f"# {REPOSITORY}\n"

    def test_git_identity_and_credential_helper_set_in_the_clone(self, remote) -> None:
        workspace = clone(_envelope(), TOKEN)
        assert _local_config(workspace.path, "user.name") == [LOGIN]
        assert _local_config(workspace.path, "user.email") == [f"{USER_ID}+{LOGIN}@users.noreply.github.com"]
        # The empty entry resets any helper inherited from the system or global config.
        assert _local_config(workspace.path, "--get-all", "credential.helper") == ["", "!gh auth git-credential"]

    def test_token_kept_out_of_argv_url_and_git_config(self, remote, gh) -> None:
        with patch("marvin.workspace.subprocess.run", wraps=subprocess.run) as run:
            workspace = clone(_envelope(), TOKEN)
        assert run.call_count > 0
        for call in run.call_args_list:
            assert all(TOKEN not in arg for arg in call.args[0])
            assert call.kwargs["env"]["GH_TOKEN"] == TOKEN
        assert gh.calls == [{"argv": ["api", "user"], "gh_token": TOKEN}]
        assert _local_config(workspace.path, "remote.origin.url") == [f"https://github.com/{REPOSITORY}.git"]
        assert TOKEN not in (workspace.path / ".git" / "config").read_text(encoding="utf-8")
        assert remote.global_config.read_text(encoding="utf-8") == ""

    def test_task_id_not_used_in_the_path(self, remote) -> None:
        workspace = clone(_envelope(task_id="../escape"), TOKEN)
        assert workspace.path.parent.parent == remote.workspace_root.resolve()
        assert "escape" not in str(workspace.path)


class TestCloneFailures:
    def test_missing_remote(self, remote) -> None:
        with pytest.raises(WorkspaceError, match=r"git .* clone .* failed: ") as exc_info:
            clone(_envelope("acme-corp/does-not-exist"), TOKEN)
        assert TOKEN not in str(exc_info.value)

    def test_gh_api_user_failure_scrubs_the_token(self, remote, monkeypatch) -> None:
        monkeypatch.setenv("GH_STUB_FAIL", "api user")
        with pytest.raises(WorkspaceError, match="gh api user failed") as exc_info:
            clone(_envelope(), TOKEN)
        assert TOKEN not in str(exc_info.value)
        assert "Bad credentials: [REDACTED]" in str(exc_info.value)
        assert list(remote.workspace_root.iterdir()) == []  # it fails before anything is written

    def test_gh_not_installed(self, fake_remote, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("PATH", str(tmp_path / "no-bin"))
        with pytest.raises(WorkspaceError, match="gh api user failed"):
            clone(_envelope(), TOKEN)

    def test_missing_workspace_root(self, remote, tmp_path) -> None:
        with pytest.raises(WorkspaceError, match="cannot create a run directory"):
            clone(_envelope(), TOKEN, root=tmp_path / "missing")

    def test_empty_token_fails_before_gh_runs(self, remote, gh) -> None:
        with pytest.raises(WorkspaceError, match="GitHub token required"):
            clone(_envelope(), "")
        assert gh.calls == []
        assert list(remote.workspace_root.iterdir()) == []

    @pytest.mark.parametrize("repository", ["acme-corp/..", "acme-corp/../../escape"], ids=["root", "outside-root"])
    def test_destination_outside_the_root_rejected_before_cloning(self, remote, repository) -> None:
        envelope = TaskEnvelope.model_construct(repository=repository)  # skips the envelope's own check
        with (
            patch("marvin.workspace.subprocess.run", wraps=subprocess.run) as run,
            pytest.raises(WorkspaceError, match="not inside the workspace root"),
        ):
            clone(envelope, TOKEN)
        assert [call.args[0] for call in run.call_args_list] == [["gh", "api", "user"]]


class TestBranchName:
    @pytest.mark.parametrize(
        ("title", "expected"),
        [
            pytest.param("bug: crash on empty invoice", "fix/42-crash-on-empty-invoice", id="bug"),
            pytest.param("fix: crash on empty invoice", "fix/42-crash-on-empty-invoice", id="fix"),
            pytest.param("fix(api)!: drop the v1 endpoints", "fix/42-drop-the-v1-endpoints", id="scope-and-bang"),
            pytest.param("Fix: crash on empty invoice", "fix/42-crash-on-empty-invoice", id="capitalised"),
            pytest.param("chore: bump boto3", "chore/42-bump-boto3", id="chore"),
            pytest.param("ci: cache the uv download", "chore/42-cache-the-uv-download", id="ci"),
            pytest.param("docs: explain the branch step", "chore/42-explain-the-branch-step", id="docs"),
            pytest.param("refactor: split the runner", "chore/42-split-the-runner", id="refactor"),
            pytest.param("feat: export invoices as csv", "feature/42-export-invoices-as-csv", id="feat"),
            pytest.param("perf: cache the context", "feature/42-cache-the-context", id="other-prefix"),
            pytest.param("Export invoices as CSV", "feature/42-export-invoices-as-csv", id="no-prefix"),
            pytest.param("Add retry: handle 429", "feature/42-add-retry-handle-429", id="colon-after-the-first-word"),
            pytest.param("fix: don't retry", "fix/42-don-t-retry", id="apostrophe"),
            pytest.param("feat: invoices — CSV / PDF", "feature/42-invoices-csv-pdf", id="dash-and-slash"),
            pytest.param("feat: --dry-run flag!!", "feature/42-dry-run-flag", id="leading-and-trailing-punctuation"),
            pytest.param("feat: Café menu", "feature/42-cafe-menu", id="accent-folded"),
            pytest.param("feat: export invoices as csv nightly", "feature/42-export-invoices-as-csv", id="truncated"),
            pytest.param("feat: export", "feature/42-export", id="short"),
            pytest.param("feat: 請求書のエクスポート", "feature/42-issue", id="no-ascii-words"),
            pytest.param("🎉", "feature/42-issue", id="emoji-only"),
        ],
    )
    def test_derived_from_the_title(self, title, expected) -> None:
        assert branch_name(42, title) == expected


class TestCheckoutBranchDevelop:
    def test_new_branch_starts_from_the_default_branch(self, remote, gh) -> None:
        workspace = _checked_out(_envelope())
        assert (workspace.branch, workspace.default_branch, workspace.pr_number) == (WORK_BRANCH, "main", None)
        assert _git_out(workspace.path, "branch", "--show-current") == WORK_BRANCH
        assert _git_out(workspace.path, "rev-parse", "HEAD") == _git_out(workspace.path, "rev-parse", "origin/main")
        # With origin/main as its upstream, the agent's plain `git push` would target the default branch.
        assert _upstream(workspace.path, WORK_BRANCH) == ""
        assert gh.argvs == [["issue", "view", "42", "--repo", REPOSITORY, "--json", "title"]]

    def test_existing_remote_branch_reused(self, remote) -> None:
        commit = remote.add_branch(REPOSITORY, WORK_BRANCH)
        workspace = _checked_out(_envelope())
        assert workspace.branch == WORK_BRANCH
        assert _git_out(workspace.path, "rev-parse", "HEAD") == commit
        assert _upstream(workspace.path, WORK_BRANCH) == f"refs/remotes/origin/{WORK_BRANCH}"

    def test_default_branch_read_from_the_remote(self, fake_remote) -> None:
        bare = fake_remote.add(REPOSITORY)
        _git_out(bare, "branch", "--move", "main", "trunk")
        workspace = _checked_out(_envelope())
        assert workspace.default_branch == "trunk"
        assert _git_out(workspace.path, "rev-parse", "HEAD") == _git_out(workspace.path, "rev-parse", "origin/trunk")

    def test_pull_url_branches_from_the_pr_title(self, remote, gh) -> None:
        gh.set(title="fix: reject empty invoices")  # `gh issue view` reads a PR's title too
        workspace = _checked_out(_envelope(issue_url=f"https://github.com/{REPOSITORY}/pull/7"))
        assert workspace.branch == "fix/7-reject-empty-invoices"
        assert gh.argvs == [["issue", "view", "7", "--repo", REPOSITORY, "--json", "title"]]


class TestCheckoutBranchReview:
    def test_pull_url_checked_out_directly(self, remote, gh) -> None:
        head = remote.add_branch(REPOSITORY, PR_HEAD)
        gh.set(prs={7: ("OPEN", PR_HEAD)})
        workspace = _checked_out(_envelope(action="review", issue_url=f"https://github.com/{REPOSITORY}/pull/7"))
        assert (workspace.branch, workspace.pr_number) == (PR_HEAD, 7)
        assert _git_out(workspace.path, "rev-parse", "HEAD") == head
        assert gh.argvs == [["pr", "checkout", "7", "--repo", REPOSITORY]]

    def test_issue_url_resolves_to_the_open_pr_that_closes_it(self, remote, gh) -> None:
        head = remote.add_branch(REPOSITORY, PR_HEAD)
        gh.set(linked=[_closing_pr(7)], prs={7: ("OPEN", PR_HEAD)})
        workspace = _checked_out(_envelope(action="review"))
        assert (workspace.branch, workspace.pr_number) == (PR_HEAD, 7)
        assert _git_out(workspace.path, "rev-parse", "HEAD") == head
        assert gh.argvs == [
            ["issue", "view", "42", "--repo", REPOSITORY, "--json", "closedByPullRequestsReferences"],
            ["pr", "view", "7", "--repo", REPOSITORY, "--json", "state"],
            ["pr", "checkout", "7", "--repo", REPOSITORY],
        ]

    def test_merged_pr_ignored(self, remote, gh) -> None:
        remote.add_branch(REPOSITORY, PR_HEAD)
        gh.set(
            linked=[_closing_pr(6), _closing_pr(7)],
            prs={6: ("MERGED", "feature/42-first-attempt"), 7: ("OPEN", PR_HEAD)},
        )
        workspace = _checked_out(_envelope(action="review"))
        assert (workspace.branch, workspace.pr_number) == (PR_HEAD, 7)

    def test_reference_to_another_repository_ignored(self, remote, gh) -> None:
        remote.add_branch(REPOSITORY, PR_HEAD)
        # This repository has an open PR 7 too, so only the reference's repository tells the two apart.
        gh.set(
            linked=[_closing_pr(7, "other-org/billing-api"), _closing_pr(8, "Acme-Corp/Billing-API")],
            prs={7: ("OPEN", "feature/unrelated"), 8: ("OPEN", PR_HEAD)},
        )
        workspace = _checked_out(_envelope(action="review"))
        assert (workspace.branch, workspace.pr_number) == (PR_HEAD, 8)
        assert ["pr", "view", "7", "--repo", REPOSITORY, "--json", "state"] not in gh.argvs

    @pytest.mark.parametrize(
        ("open_prs", "message"),
        [
            ([], "issue #42 has 0 open PRs that close it; a review needs exactly 1"),
            ([7, 8], "issue #42 has 2 open PRs that close it (#7, #8); a review needs exactly 1"),
        ],
        ids=["no-pr", "two-prs"],
    )
    def test_fails_without_exactly_one_open_pr(self, remote, gh, open_prs, message) -> None:
        gh.set(linked=[_closing_pr(n) for n in open_prs], prs=dict.fromkeys(open_prs, ("OPEN", PR_HEAD)))
        envelope = _envelope(action="review")
        workspace = clone(envelope, TOKEN)
        with pytest.raises(WorkspaceError) as exc_info:
            checkout_branch(workspace, envelope, TOKEN)
        assert str(exc_info.value) == message
        assert not [argv for argv in gh.argvs if argv[:2] == ["pr", "checkout"]]
        assert _git_out(workspace.path, "branch", "--show-current") == "main"


class TestCheckoutBranchFailures:
    @pytest.mark.parametrize("action", ["develop", "review"])
    def test_token_kept_out_of_argv(self, remote, gh, action) -> None:
        remote.add_branch(REPOSITORY, PR_HEAD)
        gh.set(linked=[_closing_pr(7)], prs={7: ("OPEN", PR_HEAD)})
        envelope = _envelope(action=action)
        workspace = clone(envelope, TOKEN)
        with patch("marvin.workspace.subprocess.run", wraps=subprocess.run) as run:
            checkout_branch(workspace, envelope, TOKEN)
        assert run.call_count > 0
        for call in run.call_args_list:
            assert all(TOKEN not in arg for arg in call.args[0])
            assert call.kwargs["env"]["GH_TOKEN"] == TOKEN

    def test_gh_failure_scrubs_the_token(self, remote, monkeypatch) -> None:
        monkeypatch.setenv("GH_STUB_FAIL", "issue view")
        envelope = _envelope()
        workspace = clone(envelope, TOKEN)
        with pytest.raises(WorkspaceError, match=r"gh issue view 42 .* failed: ") as exc_info:
            checkout_branch(workspace, envelope, TOKEN)
        assert TOKEN not in str(exc_info.value)
        assert "Bad credentials: [REDACTED]" in str(exc_info.value)

    def test_unexpected_gh_json_fails(self, remote, gh) -> None:
        gh.set(title=None)  # `{"title": null}`
        envelope = _envelope()
        workspace = clone(envelope, TOKEN)
        with pytest.raises(WorkspaceError, match=r"^gh issue view 42 .* --json title returned unexpected JSON$"):
            checkout_branch(workspace, envelope, TOKEN)


class TestRun:
    def test_failure_message_kept_when_there_is_no_token(self) -> None:
        # Scrubbing an empty token would put the marker between every character.
        with pytest.raises(WorkspaceError) as exc_info:
            workspace_module._run([sys.executable, "-c", "import sys; sys.exit('boom')"], None, "")
        assert str(exc_info.value).endswith(" failed: boom")


def _log_lines(out: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in out.splitlines()]


def _run_main(monkeypatch, envelope_dict: dict[str, Any]) -> tuple[int, MagicMock, list[Path]]:
    """Run entrypoint.main() through the real clone step, with credentials, S3 and the runner patched.

    Returns the exit code, the patched AgentRunner class and the cwd the agent ran in.
    """
    monkeypatch.setenv("TASK_ENVELOPE_JSON", json.dumps(envelope_dict))
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    agent_cwd: list[Path] = []

    def chat(*_args: Any, **_kwargs: Any) -> LoopResult:
        agent_cwd.append(Path.cwd())
        return LoopResult(fake_text("reply"), "reply", [], RunOutcome.SUCCEEDED)

    with (
        patch("entrypoint.CredentialResolver.resolve", return_value=None),
        patch("entrypoint.ContextBundleService"),
        patch("entrypoint.AgentRunner") as mock_runner_cls,
    ):
        mock_runner_cls.return_value.chat = AsyncMock(side_effect=chat)
        exit_code = entrypoint.main()
    return exit_code, mock_runner_cls, agent_cwd


class TestEntrypointCloneStep:
    def test_agent_runs_in_the_clone(self, monkeypatch, capsys, remote) -> None:
        exit_code, mock_runner_cls, agent_cwd = _run_main(monkeypatch, _envelope_dict())
        assert exit_code == 0
        out, err = capsys.readouterr()
        [cloned] = [line for line in _log_lines(out) if line.get("step") == "clone" and line["status"] == "ok"]
        path = Path(cloned["workspace"])
        assert agent_cwd == [path]
        assert path.name == "billing-api"
        assert path.parent.parent == remote.workspace_root.resolve()
        assert TOKEN not in out + err + str(mock_runner_cls.return_value.chat.call_args)

    @pytest.mark.parametrize(
        ("repository", "gh_stub_fail"),
        [("acme-corp/does-not-exist", ""), (REPOSITORY, "api user")],
        ids=["missing-remote", "gh-api-user-fails"],
    )
    def test_clone_failure_returns_2_without_the_token(
        self, monkeypatch, capsys, remote, repository, gh_stub_fail
    ) -> None:
        monkeypatch.setenv("GH_STUB_FAIL", gh_stub_fail)
        exit_code, mock_runner_cls, _ = _run_main(monkeypatch, _envelope_dict(repository))
        assert exit_code == 2
        mock_runner_cls.assert_not_called()
        out, err = capsys.readouterr()
        assert TOKEN not in out + err
        [failed] = [line for line in _log_lines(out) if line["event"] == "Failed to clone repository"]
        assert failed["step"] == "clone"
        assert failed["status"] == "failed"


class TestEntrypointBranchStep:
    def test_agent_runs_on_the_branch_with_the_environment_block(self, monkeypatch, capsys, remote) -> None:
        exit_code, mock_runner_cls, agent_cwd = _run_main(monkeypatch, _envelope_dict())
        assert exit_code == 0
        [path] = agent_cwd
        prompt = mock_runner_cls.return_value.chat.call_args.args[0]
        assert prompt.startswith(
            f"Working directory: {path}\n"
            f"Repository: {REPOSITORY}\n"
            f"Issue: https://github.com/{REPOSITORY}/issues/42\n"
            f"Work branch: {WORK_BRANCH}\n"
            "Action: develop\n\n"
        )
        assert _git_out(path, "branch", "--show-current") == WORK_BRANCH
        out, err = capsys.readouterr()
        [branched] = [line for line in _log_lines(out) if line.get("step") == "branch" and line["status"] == "ok"]
        assert branched["branch"] == WORK_BRANCH
        assert TOKEN not in out + err + prompt

    @pytest.mark.parametrize(
        ("action", "open_prs", "gh_stub_fail", "error"),
        [
            ("review", [], "", "issue #42 has 0 open PRs that close it; a review needs exactly 1"),
            ("review", [7, 8], "", "issue #42 has 2 open PRs that close it (#7, #8); a review needs exactly 1"),
            ("develop", [], "issue view", " --json title failed: HTTP 401: Bad credentials: [REDACTED]"),
        ],
        ids=["review-no-pr", "review-two-prs", "gh-issue-view-fails"],
    )
    def test_branch_failure_returns_2_without_the_token(
        self, monkeypatch, capsys, remote, gh, action, open_prs, gh_stub_fail, error
    ) -> None:
        monkeypatch.setenv("GH_STUB_FAIL", gh_stub_fail)
        gh.set(linked=[_closing_pr(n) for n in open_prs], prs=dict.fromkeys(open_prs, ("OPEN", PR_HEAD)))
        exit_code, mock_runner_cls, _ = _run_main(monkeypatch, _envelope_dict(action=action))
        assert exit_code == 2
        mock_runner_cls.assert_not_called()
        out, err = capsys.readouterr()
        assert TOKEN not in out + err
        [failed] = [line for line in _log_lines(out) if line["event"] == "Failed to check out the work branch"]
        assert (failed["step"], failed["status"]) == ("branch", "failed")
        assert failed["error"].endswith(error)
