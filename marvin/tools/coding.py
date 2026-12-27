# Copyright (c) 2026 MNKT
"""Coding tools for file operations, shell execution, web fetching, and GitHub."""

import asyncio
import fnmatch
import itertools
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, TextIO
from urllib.request import Request

from marvin.settings import TOOL_OUTPUT_MAX_BYTES, TOOL_OUTPUT_MAX_LINES
from marvin.tools.base import BaseTool, ToolParameter, ToolResult, ToolStatus
from marvin.tools.truncate import OutputCapture, cap_head, measure, read_body
from marvin.tools.urls import safe_urlopen

if TYPE_CHECKING:
    import io
    from collections.abc import Callable, Iterator


_READ_MAX_LINE_CHARS = 2000  # a longer line is cut, with a marker giving its length
_READ_CHUNK_CHARS = 64 * 1024  # how much `read` takes at a time when it skips or counts


def _read_notice(first: int, last: int, total: int) -> str:
    return f"[Showing lines {first}-{last} of {total}. Use offset={last + 1} to continue.]"


# The room the read notice takes after the last line: a blank line, then the notice with numbers up to sys.maxsize.
_READ_NOTICE_LINES, _READ_NOTICE_BYTES = measure("\n" + _read_notice(sys.maxsize, sys.maxsize, sys.maxsize))


def _read_line(f: TextIO) -> str:
    """The next line of `f` ("" at the end), cut to _READ_MAX_LINE_CHARS; the rest of a longer line is skipped."""
    line = f.readline(_READ_MAX_LINE_CHARS + 1)
    if len(line) <= _READ_MAX_LINE_CHARS or line.endswith("\n"):
        return line
    length = len(line)
    while rest := f.readline(_READ_CHUNK_CHARS):
        length += len(rest)
        if rest.endswith("\n"):
            return f"{line[:_READ_MAX_LINE_CHARS]}… [line truncated, {length - 1} chars]\n"
    return f"{line[:_READ_MAX_LINE_CHARS]}… [line truncated, {length} chars]"


def _count_lines_left(f: TextIO) -> int:
    count, last = 0, "\n"
    while chunk := f.read(_READ_CHUNK_CHARS):
        count += chunk.count("\n")
        last = chunk[-1]
    return count if last == "\n" else count + 1


def _read_lines(f: TextIO, path: str, start: int, limit: int) -> ToolResult:
    """Lines `start` on of `f`, `limit` of them when positive, within the output cap and its notice."""
    stop = start + limit if limit > 0 else None  # the first line not asked for
    max_lines = TOOL_OUTPUT_MAX_LINES - _READ_NOTICE_LINES
    max_bytes = TOOL_OUTPUT_MAX_BYTES - _READ_NOTICE_BYTES
    shown: list[str] = []
    size = number = 0
    more = False  # lines remain after the shown ones
    while line := _read_line(f):
        number += 1
        if number < start:
            continue
        line_bytes = len(line.encode())
        if number == stop or (shown and (len(shown) == max_lines or size + line_bytes > max_bytes)):
            more = True
            break
        shown.append(line)
        size += line_bytes
    total = number + _count_lines_left(f) if more else number
    last = start + len(shown) - 1
    output = "".join(shown)
    if more:  # every shown line ends with a newline: only the file's last line may lack one
        output += "\n" + _read_notice(start, last, total)
    return ToolResult.success(
        output=output,
        data={
            "path": path,
            "lines_read": len(shown),
            "total_lines": total,
            "next_offset": last + 1 if more else None,
            "truncated": more and number != stop,  # the cap, not `limit`, ended the read
        },
    )


class ReadTool(BaseTool):
    """Read the contents of a file."""

    name = "read"
    description = (
        "Read the contents of a file at the given path. Returns the file content as text: at most "
        f"{TOOL_OUTPUT_MAX_LINES} lines or {TOOL_OUTPUT_MAX_BYTES} bytes per call, with lines over "
        f"{_READ_MAX_LINE_CHARS} characters cut. When lines remain, the result ends with the offset to continue from."
    )
    parameters = [
        ToolParameter(
            name="path",
            type="string",
            description="Absolute or relative path to the file to read.",
            required=True,
        ),
        ToolParameter(
            name="offset",
            type="number",
            description="Line number to start reading from (1-indexed). Defaults to 1.",
            required=False,
            default=1,
        ),
        ToolParameter(
            name="limit",
            type="number",
            description="Maximum number of lines to read. Defaults to all lines, up to the output cap.",
            required=False,
            default=0,
        ),
    ]

    async def execute(self, path: str, offset: int = 1, limit: int = 0) -> ToolResult:
        """Read file lines, a line at a time, so memory stays bounded whatever the file size."""
        try:
            with Path(path).expanduser().open(encoding="utf-8", errors="replace") as f:
                return _read_lines(f, path, max(1, int(offset)), int(limit))
        except FileNotFoundError:
            return ToolResult.from_error(f"File not found: {path}")
        except PermissionError:
            return ToolResult.from_error(f"Permission denied: {path}")
        except OSError as exc:
            return ToolResult.from_error(f"Error reading file: {exc}")


class WriteTool(BaseTool):
    """Write or overwrite a file."""

    name = "write"
    description = "Write content to a file, creating it if it does not exist or overwriting it if it does."
    require_approval = True
    parameters = [
        ToolParameter(
            name="path",
            type="string",
            description="Absolute or relative path to the file to write.",
            required=True,
        ),
        ToolParameter(
            name="content",
            type="string",
            description="Content to write to the file.",
            required=True,
        ),
    ]

    async def execute(self, path: str, content: str) -> ToolResult:
        """Write content to a file."""
        try:
            expanded = Path(path).expanduser()
            expanded.resolve().parent.mkdir(parents=True, exist_ok=True)
            expanded.write_text(content, encoding="utf-8")
            return ToolResult.success(
                output=f"Successfully wrote {len(content)} characters to {path}.",
                data={"path": path, "bytes_written": len(content.encode("utf-8"))},
            )
        except PermissionError:
            return ToolResult.from_error(f"Permission denied: {path}")
        except OSError as exc:
            return ToolResult.from_error(f"Error writing file: {exc}")


class EditTool(BaseTool):
    """Perform a targeted string replacement in a file."""

    name = "edit"
    description = (
        "Replace an exact string in a file with new text. The old_string must appear exactly once in the file."
    )
    require_approval = True
    parameters = [
        ToolParameter(
            name="path",
            type="string",
            description="Path to the file to edit.",
            required=True,
        ),
        ToolParameter(
            name="old_string",
            type="string",
            description="The exact string to find and replace. Must be unique in the file.",
            required=True,
        ),
        ToolParameter(
            name="new_string",
            type="string",
            description="The replacement string.",
            required=True,
        ),
    ]

    async def execute(self, path: str, old_string: str, new_string: str) -> ToolResult:
        """Replace a string in a file."""
        try:
            expanded = Path(path).expanduser()
            content = expanded.read_text(encoding="utf-8")

            count = content.count(old_string)
            if count == 0:
                return ToolResult.from_error(f"String not found in {path}.")
            if count > 1:
                return ToolResult.from_error(
                    f"String appears {count} times in {path}. Provide more context to make it unique."
                )

            new_content = content.replace(old_string, new_string, 1)
            expanded.write_text(new_content, encoding="utf-8")

            return ToolResult.success(
                output=f"Successfully replaced 1 occurrence in {path}.",
                data={"path": path, "replacements": 1},
            )
        except FileNotFoundError:
            return ToolResult.from_error(f"File not found: {path}")
        except PermissionError:
            return ToolResult.from_error(f"Permission denied: {path}")
        except OSError as exc:
            return ToolResult.from_error(f"Error editing file: {exc}")


class ApplyPatchTool(BaseTool):
    """Apply a unified diff patch to one or more files."""

    name = "apply_patch"
    description = (
        "Apply a unified diff patch (as produced by `diff -u` or `git diff`) to files. "
        "Provide the full patch text including file headers."
    )
    require_approval = True
    parameters = [
        ToolParameter(
            name="patch",
            type="string",
            description="The unified diff patch text to apply.",
            required=True,
        ),
    ]

    async def execute(self, patch: str) -> ToolResult:
        """Apply a patch using the `patch` command."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "patch",
                "-p1",
                "--forward",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(input=patch.encode()), timeout=30)
            if proc.returncode == 0:
                return ToolResult.success(
                    output=stdout.decode(),
                    data={"applied": True, "return_code": proc.returncode},
                )
            return ToolResult.from_error(
                f"patch exited with code {proc.returncode}: {stderr.decode()}",
                output=stdout.decode(),
            )
        except FileNotFoundError:
            return ToolResult.from_error("'patch' command not found. Install it with: apt install patch")
        except TimeoutError:
            return ToolResult.from_error("patch command timed out")
        except OSError as exc:
            return ToolResult.from_error(f"Error applying patch: {exc}")


_EXEC_DEFAULT_TIMEOUT = 120  # seconds
_KILL_GRACE_SECONDS = 3.0  # how long a process group gets to exit after SIGTERM before SIGKILL
_PIPE_DRAIN_SECONDS = 0.5  # how long the output pipes may stay open after the shell exits
_POLL_SECONDS = 0.05
_READ_CHUNK_BYTES = 64 * 1024


def _signal_group(pgid: int, sig: int) -> bool:
    """Send `sig` to process group `pgid`; False once the group has no members left."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    return True


async def _poll_until(condition: Callable[[], bool], seconds: float) -> bool:
    """Check `condition` every _POLL_SECONDS until it holds (True) or `seconds` pass (False)."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_POLL_SECONDS)
    return True


async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
    """SIGTERM the process group `proc` leads, SIGKILL it if any member outlives the grace period, then reap `proc`."""
    if _signal_group(proc.pid, signal.SIGTERM):
        await _poll_until(lambda: not _signal_group(proc.pid, 0), _KILL_GRACE_SECONDS)
        _signal_group(proc.pid, signal.SIGKILL)
    await _poll_until(lambda: proc.returncode is not None, _KILL_GRACE_SECONDS)


async def _read_into(stream: asyncio.StreamReader, write: Callable[[bytes], object]) -> None:
    """Pass `stream` to `write` until EOF, a chunk at a time; what was read survives cancellation."""
    while chunk := await stream.read(_READ_CHUNK_BYTES):
        write(chunk)


class ExecTool(BaseTool):
    """Primary interface for invoking CLI tools and shell commands."""

    name = "exec"
    description = (
        "The primary interface for invoking CLI tools and shell commands. "
        "Use this to call any installed CLI — gh, git, or any other tool on PATH. "
        "Prefer this over specialised wrappers when a CLI already exists for the task. "
        "Commands run with stdin closed and are terminated on timeout; "
        "start servers and other background jobs with the `process` tool. "
        "Increase timeout for long-running tools (e.g. a full test suite or a large build). "
        "stdout and stderr come back as one stream. Output over the output cap keeps its last lines, "
        "and the full output is saved to a file named in the result."
    )
    require_approval = True
    parameters = [
        ToolParameter(
            name="command",
            type="string",
            description="The shell command to execute.",
            required=True,
        ),
        ToolParameter(
            name="cwd",
            type="string",
            description="Working directory for the command. Defaults to current directory.",
            required=False,
            default="",
        ),
        ToolParameter(
            name="timeout",
            type="number",
            description=(
                f"Timeout in seconds. Defaults to {_EXEC_DEFAULT_TIMEOUT}. Pass a larger value for long-running CLIs."
            ),
            required=False,
            default=_EXEC_DEFAULT_TIMEOUT,
        ),
    ]

    async def execute(self, command: str, cwd: str = "", timeout: int = _EXEC_DEFAULT_TIMEOUT) -> ToolResult:
        """Execute a shell command in its own process group, with stdin closed."""
        work_dir = Path(cwd).expanduser() if cwd else None
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,  # one ordered stream: one tail to show, one spill file
                cwd=work_dir,
                start_new_session=True,  # the shell leads a new process group, so killpg reaches its children
            )
        except OSError as exc:
            return ToolResult.from_error(f"Error executing command: {exc}")

        assert proc.stdout is not None  # stdout is PIPE
        with OutputCapture("exec") as capture:  # bounded memory, however much the command prints
            reader = asyncio.create_task(_read_into(proc.stdout, capture.write))
            pipes_held = False
            try:
                # Watch the shell itself: Process.wait() also waits for background children that inherited the pipe.
                exited = await _poll_until(lambda: proc.returncode is not None, timeout)
                if exited:
                    _, pending = await asyncio.wait([reader], timeout=_PIPE_DRAIN_SECONDS)
                    pipes_held = bool(pending)
                if pipes_held or not exited:
                    await _terminate_process_group(proc)
                    await asyncio.wait([reader], timeout=_PIPE_DRAIN_SECONDS)
            except asyncio.CancelledError:
                await _terminate_process_group(proc)
                raise
            finally:
                reader.cancel()

            # to_model_content() appends a failed call's error after a blank line. The rendered output leaves room
            # for it, so the cap never cuts the notice that ends the output.
            if not exited:
                message = (
                    f"Command timed out after {timeout}s and was terminated. "
                    "Rerun with a larger timeout (seconds) if it needs more time."
                )
                return ToolResult.from_error(message, output=capture.render(reserve=f"\n\nError: {message}"))
            note = ""
            if pipes_held:
                note = (
                    "\n[Background processes started by the command kept its output open and were terminated. "
                    "Use the `process` tool for long-running jobs.]"
                )
            error = f"Command exited with code {proc.returncode}." if proc.returncode else None
            output = capture.render(reserve=note + (f"\n\nError: {error}" if error else "")) + note
            data = {
                "return_code": proc.returncode,
                "truncated": capture.truncated,
                "spill_path": str(capture.path) if capture.path else None,
            }
            if error is None:
                return ToolResult.success(output=output, data=data)
            return ToolResult(status=ToolStatus.ERROR, output=output, error=error, data=data)


_SEARCH_DEFAULT_LIMIT = 100
_SEARCH_TIMEOUT_SECONDS = 30
_GREP_MAX_LINE_CHARS = 500
_GLOB_MAX_ALTERNATIVES = 100  # {a,b} groups multiply: {a,b}{c,d} is 4 globs
# Both search tools: no ripgreprc, hidden files searched, .git skipped, .gitignore applied outside a git repo too,
# output sorted by path (which makes rg single-threaded).
_RG_COMMON_ARGS = ("--no-config", "--hidden", "--glob=!.git", "--no-require-git", "--sort=path", "--color=never")
_RG_NOT_FOUND = "ripgrep (rg) not found on PATH. It ships in the agent-worker image; locally: apt install ripgrep"


def _expand_braces(pattern: str) -> Iterator[str]:
    """Yield `pattern` with its `{a,b}` alternatives expanded, innermost first: `*.{py,md}` -> `*.py`, `*.md`."""
    match = re.search(r"\{([^{}]*)\}", pattern)
    if match is None:
        yield pattern
        return
    head, tail = pattern[: match.start()], pattern[match.end() :]
    for option in match[1].split(","):
        yield from _expand_braces(head + option + tail)


def _segments_match(parts: tuple[str, ...], globs: list[str]) -> bool:
    """Match path segments against glob segments: `**` spans any number of segments, the others are fnmatch globs.

    fnmatch compiles a run of `*` without backtracking. pathlib's full_match backtracks, so a glob such as
    `*a*a*a*a*a*b` hangs on a long file name.
    """
    reached = {0}  # how many path segments the glob segments so far can consume
    for glob in globs:
        if not reached:
            return False
        if glob == "**":
            reached = set(range(min(reached), len(parts) + 1))
        else:
            reached = {i + 1 for i in reached if i < len(parts) and fnmatch.fnmatchcase(parts[i], glob)}
    return len(parts) in reached


def _glob_filter(pattern: str, root: str) -> Callable[[str], bool]:
    """Return a test of whether a path under `root`, taken relative to `root`, matches the glob `pattern`.

    `**` spans directories, `{a,b}` alternates, and a pattern without `/` matches file names at any depth.
    The search tools filter rg's output with this, not with `rg --glob`: a glob overrides rg's .gitignore rules.
    Raises ValueError when the `{a,b}` groups expand to more than _GLOB_MAX_ALTERNATIVES globs.
    """
    alternatives = list(itertools.islice(_expand_braces(pattern), _GLOB_MAX_ALTERNATIVES + 1))
    if len(alternatives) > _GLOB_MAX_ALTERNATIVES:
        raise ValueError(f"The glob expands to more than {_GLOB_MAX_ALTERNATIVES} {{a,b}} alternatives.")
    globs = [(p if "/" in p else f"**/{p}").split("/") for p in alternatives]

    def matches(path: str) -> bool:
        parts = PurePosixPath(os.path.relpath(path, root)).parts
        return any(_segments_match(parts, glob) for glob in globs)

    return matches


async def _run_ripgrep(args: list[str], take: Callable[[str], str | None], limit: int, empty: str) -> ToolResult:
    """Run rg and turn each line it prints into a result with `take`; None drops the line.

    Reads until rg exits, limit + 1 results are in (the extra one reports truncation) or _SEARCH_TIMEOUT_SECONDS
    pass, then stops rg's process group if it still runs. `empty` is the output when nothing is found.
    """
    rg = shutil.which("rg")
    if rg is None:
        return ToolResult.from_error(_RG_NOT_FOUND)
    try:
        proc = await asyncio.create_subprocess_exec(
            rg,
            *_RG_COMMON_ARGS,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # its own process group, for _terminate_process_group
        )
    except OSError as exc:
        return ToolResult.from_error(f"Error running rg: {exc}")

    assert proc.stdout is not None  # both pipes exist: stdout and stderr are PIPE
    assert proc.stderr is not None
    results: list[str] = []
    stderr = bytearray()
    readers = [asyncio.create_task(_read_into(proc.stderr, stderr.extend))]
    timed_out = False
    try:
        async with asyncio.timeout(_SEARCH_TIMEOUT_SECONDS):
            while len(results) <= limit and (line := await proc.stdout.readline()):
                if (result := take(line.decode(errors="replace").removesuffix("\n"))) is not None:
                    results.append(result)
            if len(results) <= limit:  # rg closed stdout, so it is exiting
                await proc.wait()
    except TimeoutError:
        timed_out = True
    finally:  # also on cancellation
        if proc.returncode is None:
            await _terminate_process_group(proc)
        readers.append(asyncio.create_task(_read_into(proc.stdout, bytearray().extend)))  # drain, so the pipes close
        await asyncio.wait(readers, timeout=_PIPE_DRAIN_SECONDS)
        for reader in readers:
            reader.cancel()

    output = "\n".join(results[:limit])
    if timed_out:
        message = f"Search timed out after {_SEARCH_TIMEOUT_SECONDS}s. Narrow the pattern or path."
        return ToolResult.from_error(message, output=output)
    if not results and proc.returncode not in {0, 1}:  # 1: nothing found; 2: an error, such as an invalid regex
        return ToolResult.from_error(
            f"rg exited with code {proc.returncode}: {stderr.decode(errors='replace').strip()}"
        )
    truncated = len(results) > limit
    if truncated:
        note = f"\n\n[Results truncated at {limit}. Narrow the pattern or path, or raise limit.]"
        output = cap_head(output, name="search", reserve=note) + note  # so the output cap never cuts the note
    return ToolResult.success(output or empty, data={"count": min(len(results), limit), "truncated": truncated})


class GrepTool(BaseTool):
    """Search file contents with ripgrep."""

    name = "grep"
    description = (
        "Search file contents for a regular expression (ripgrep). Returns matching lines as `path:line: text`, "
        f"sorted by path; lines over {_GREP_MAX_LINE_CHARS} characters are cut. Respects .gitignore and skips .git; "
        "hidden files are searched. Prefer this over running grep or rg with `exec`."
    )
    require_approval = False
    parameters = [
        ToolParameter(
            name="pattern",
            type="string",
            description="Regular expression (Rust regex syntax), or a literal string when `literal` is true.",
            required=True,
        ),
        ToolParameter(
            name="path",
            type="string",
            description="File or directory to search. Defaults to the current directory, the repository root.",
            required=False,
            default="",
        ),
        ToolParameter(
            name="include",
            type="string",
            description=(
                "Glob for the files to search, matched against paths relative to `path`, e.g. `*.py` or "
                "`src/**/*.ts`. A glob without `/` matches file names at any depth; `{a,b}` alternates."
            ),
            required=False,
            default="",
        ),
        ToolParameter(
            name="literal",
            type="boolean",
            description="Match the pattern as a literal string, not a regular expression.",
            required=False,
            default=False,
        ),
        ToolParameter(
            name="ignore_case",
            type="boolean",
            description="Match case-insensitively.",
            required=False,
            default=False,
        ),
        ToolParameter(
            name="limit",
            type="number",
            description=f"Maximum number of matching lines to return. Defaults to {_SEARCH_DEFAULT_LIMIT}.",
            required=False,
            default=_SEARCH_DEFAULT_LIMIT,
        ),
    ]

    async def execute(
        self,
        *,
        pattern: str,
        path: str = "",
        include: str = "",
        literal: bool = False,
        ignore_case: bool = False,
        limit: int = _SEARCH_DEFAULT_LIMIT,
    ) -> ToolResult:
        """Search file contents; one `path:line: text` result per matching line."""
        root = str(Path(path).expanduser()) if path else "."
        try:
            included = _glob_filter(include, root) if include else None
        except ValueError as exc:
            return ToolResult.from_error(str(exc))

        def take(line: str) -> str | None:
            file, separator, match = line.partition("\0")  # --null ends the path with NUL, so it may contain ":"
            if not separator:  # a notice, such as "<path>: binary file matches ..."
                return line
            if included and not included(file):
                return None
            number, _, text = match.partition(":")
            text = text.rstrip()
            if len(text) > _GREP_MAX_LINE_CHARS:
                text = text[:_GREP_MAX_LINE_CHARS] + "…"
            return f"{file}:{number}: {text}"

        args = [
            "--line-number",
            "--with-filename",
            "--no-heading",
            "--null",
            # rg cuts lines longer than this many bytes, so no line overruns the stdout reader. At up to 4 bytes
            # per character, its cut always falls past ours.
            f"--max-columns={4 * _GREP_MAX_LINE_CHARS}",
            "--max-columns-preview",
        ]
        if literal:
            args.append("--fixed-strings")
        if ignore_case:
            args.append("--ignore-case")
        args += ["--regexp", pattern]  # never read as an option, even when it starts with "-"
        if path:
            args += ["--", root]
        return await _run_ripgrep(args, take, max(1, int(limit)), "No matches found.")


class GlobTool(BaseTool):
    """Find files by glob pattern with ripgrep."""

    name = "glob"
    description = (
        "Find files by glob pattern, e.g. `**/*.py` or `src/**/*.{ts,tsx}` (ripgrep). Returns paths sorted by "
        "path. Respects .gitignore and skips .git; hidden files are included."
    )
    require_approval = False
    parameters = [
        ToolParameter(
            name="pattern",
            type="string",
            description=(
                "Glob matched against paths relative to `path`. `**` matches any number of directories, `{a,b}` "
                "alternates, and a glob without `/` matches file names at any depth."
            ),
            required=True,
        ),
        ToolParameter(
            name="path",
            type="string",
            description="Directory to search. Defaults to the current directory, the repository root.",
            required=False,
            default="",
        ),
        ToolParameter(
            name="limit",
            type="number",
            description=f"Maximum number of paths to return. Defaults to {_SEARCH_DEFAULT_LIMIT}.",
            required=False,
            default=_SEARCH_DEFAULT_LIMIT,
        ),
    ]

    async def execute(self, pattern: str, path: str = "", limit: int = _SEARCH_DEFAULT_LIMIT) -> ToolResult:
        """List the files under `path` that match `pattern`."""
        root = str(Path(path).expanduser()) if path else "."
        try:
            matches = _glob_filter(pattern, root)
        except ValueError as exc:
            return ToolResult.from_error(str(exc))
        args = ["--files", "--", root] if path else ["--files"]
        return await _run_ripgrep(
            args, lambda file: file if matches(file) else None, max(1, int(limit)), "No files found."
        )


# Background process registry: session_id -> {"proc": Popen, "capture": output not yet read, "thread": reader}
_BACKGROUND_PROCESSES: dict[str, dict[str, Any]] = {}
_BACKGROUND_LOCK = threading.Lock()


def _drain(stream: io.BufferedReader, entry: dict[str, Any]) -> None:
    """Copy a session's output into its current capture until EOF, each chunk as soon as it arrives."""
    with stream:  # closed at EOF, so a long-lived worker does not leak one pipe per session
        while chunk := stream.read1(_READ_CHUNK_BYTES):
            with _BACKGROUND_LOCK:
                entry["capture"].write(chunk)


def _terminate_process_groups(procs: list[subprocess.Popen]) -> None:
    """SIGTERM each process group, SIGKILL the groups that outlive one shared grace period, then reap."""
    alive = [proc for proc in procs if _signal_group(proc.pid, signal.SIGTERM)]
    deadline = time.monotonic() + _KILL_GRACE_SECONDS
    while alive and time.monotonic() < deadline:
        time.sleep(_POLL_SECONDS)
        # poll() reaps an exited shell; until then its zombie keeps the group alive
        alive = [proc for proc in alive if proc.poll() is None or _signal_group(proc.pid, 0)]
    for proc in alive:
        _signal_group(proc.pid, signal.SIGKILL)
    for proc in procs:
        proc.wait()


def stop_background_processes() -> None:
    """Terminate every `process` session; call when an agent run ends."""
    with _BACKGROUND_LOCK:
        entries = list(_BACKGROUND_PROCESSES.values())
        _BACKGROUND_PROCESSES.clear()
        for entry in entries:
            entry["capture"].close()  # under the lock: no reader writes, or creates a spill file, after this
    _terminate_process_groups([entry["proc"] for entry in entries])


class ProcessTool(BaseTool):
    """Manage background shell sessions."""

    name = "process"
    description = (
        "Manage long-running background processes. "
        "Actions: start (launch a background command), status (check if running), "
        "output (read what the command printed since the last output call, stdout and stderr as one stream; "
        "over the output cap, its last lines, with the full output saved to a file named in the result), "
        "stop (terminate), list (list all sessions). Sessions are stopped when the run ends."
    )
    require_approval = True
    parameters = [
        ToolParameter(
            name="action",
            type="string",
            description="Action: 'start', 'status', 'output', 'stop', 'list'.",
            required=True,
            enum=["start", "status", "output", "stop", "list"],
        ),
        ToolParameter(
            name="session_id",
            type="string",
            description="Session identifier (required for status, output, stop).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="command",
            type="string",
            description="Shell command to run (required for start).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="cwd",
            type="string",
            description="Working directory (used with start).",
            required=False,
            default="",
        ),
    ]

    async def execute(
        self,
        action: str,
        session_id: str = "",
        command: str = "",
        cwd: str = "",
    ) -> ToolResult:
        """Manage background processes."""
        if action == "list":
            with _BACKGROUND_LOCK:
                sessions = list(_BACKGROUND_PROCESSES.keys())
            return ToolResult.success(
                output=f"Active sessions: {sessions}",
                data={"sessions": sessions},
            )

        if action == "start":
            if not command:
                return ToolResult.from_error("command is required for action=start")
            if not session_id:
                return ToolResult.from_error("session_id is required for action=start")
            with _BACKGROUND_LOCK:
                if session_id in _BACKGROUND_PROCESSES:
                    return ToolResult.from_error(
                        f"Session '{session_id}' already exists. Stop it first or use another session_id."
                    )
            work_dir = Path(cwd).expanduser() if cwd else None
            try:
                proc = subprocess.Popen(  # noqa: S602
                    command,
                    shell=True,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=work_dir,
                    start_new_session=True,  # its own process group, so stop reaches the shell's children
                )
                session: dict[str, Any] = {"proc": proc, "capture": OutputCapture(f"process-{session_id}")}
                session["thread"] = threading.Thread(target=_drain, args=(proc.stdout, session), daemon=True)
                session["thread"].start()
                with _BACKGROUND_LOCK:
                    _BACKGROUND_PROCESSES[session_id] = session
                return ToolResult.success(
                    output=f"Started session '{session_id}' (pid {proc.pid}).",
                    data={"session_id": session_id, "pid": proc.pid},
                )
            except OSError as exc:
                return ToolResult.from_error(f"Failed to start process: {exc}")

        with _BACKGROUND_LOCK:
            entry = _BACKGROUND_PROCESSES.get(session_id)
        if entry is None:
            return ToolResult.from_error(f"Session '{session_id}' not found.")

        proc = entry["proc"]

        if action == "status":
            running = proc.poll() is None
            return ToolResult.success(
                output=f"Session '{session_id}' is {'running' if running else 'finished'}.",
                data={"session_id": session_id, "running": running, "pid": proc.pid},
            )

        if action == "output":
            with _BACKGROUND_LOCK:  # the next read window starts now
                capture = entry["capture"]
                entry["capture"] = OutputCapture(f"process-{session_id}")
            with capture:
                output = capture.render()
            return ToolResult.success(
                output=output,
                data={
                    "session_id": session_id,
                    "lines": capture.total_lines,
                    "truncated": capture.truncated,
                    "spill_path": str(capture.path) if capture.path else None,
                },
            )

        if action == "stop":
            with _BACKGROUND_LOCK:
                _BACKGROUND_PROCESSES.pop(session_id, None)
                entry["capture"].close()  # unread output is dropped
            await asyncio.to_thread(_terminate_process_groups, [proc])
            return ToolResult.success(
                output=f"Session '{session_id}' terminated.",
                data={"session_id": session_id},
            )

        return ToolResult.from_error(f"Unknown action: {action}")


class WebFetchTool(BaseTool):
    """Fetch the content of a URL as plain text or markdown."""

    name = "web_fetch"
    description = "Fetch the content of a URL and return it as plain text."
    parameters = [
        ToolParameter(
            name="url",
            type="string",
            description="The URL to fetch.",
            required=True,
        ),
        ToolParameter(
            name="timeout",
            type="number",
            description="Request timeout in seconds. Defaults to 15.",
            required=False,
            default=15,
        ),
    ]

    async def execute(self, url: str, timeout: int = 15) -> ToolResult:
        """Fetch URL content."""
        try:
            loop = asyncio.get_event_loop()
            content, note = await loop.run_in_executor(None, self._fetch, url, timeout)
            return ToolResult.success(
                output=cap_head(content, name=self.name, reserve=note) + note,
                data={"url": url, "length": len(content)},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.from_error(f"Failed to fetch {url}: {exc}")

    def _fetch(self, url: str, timeout: int) -> tuple[str, str]:
        """The page as plain text, and the note `read_body` gives when the body is over its bound."""
        req = Request(url, headers={"User-Agent": "marvin-manager/1.0"})  # noqa: S310
        with safe_urlopen(req, timeout=timeout) as response:
            raw, note = read_body(response)
            charset = response.headers.get_content_charset() or "utf-8"
            text = raw.decode(charset, errors="replace")
        # Strip HTML tags for readability
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip(), note


class GitHubIssueTool(BaseTool):
    """Interact with GitHub issues via the gh CLI."""

    name = "github_issue"
    description = (
        "View, comment on, label, or close a GitHub issue using the gh CLI. Requires GITHUB_TOKEN environment variable."
    )
    require_approval = False
    parameters = [
        ToolParameter(
            name="action",
            type="string",
            description="Action: 'view', 'comment', 'add_label', 'remove_label', 'close'.",
            required=True,
            enum=["view", "comment", "add_label", "remove_label", "close"],
        ),
        ToolParameter(
            name="issue_url",
            type="string",
            description="Full URL of the GitHub issue (e.g. https://github.com/owner/repo/issues/1).",
            required=True,
        ),
        ToolParameter(
            name="body",
            type="string",
            description="Comment body (required for action=comment).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="label",
            type="string",
            description="Label name (required for action=add_label or action=remove_label).",
            required=False,
            default="",
        ),
    ]

    async def execute(
        self,
        action: str,
        issue_url: str,
        body: str = "",
        label: str = "",
    ) -> ToolResult:
        """Execute a GitHub issue action via gh CLI."""
        token = os.getenv("GITHUB_TOKEN", "")
        if not token:
            return ToolResult.from_error("GITHUB_TOKEN environment variable is not set")

        env = {**os.environ, "GITHUB_TOKEN": token}

        if action == "view":
            cmd = ["gh", "issue", "view", issue_url]
        elif action == "comment":
            if not body:
                return ToolResult.from_error("body is required for action=comment")
            cmd = ["gh", "issue", "comment", issue_url, "--body", body]
        elif action == "add_label":
            if not label:
                return ToolResult.from_error("label is required for action=add_label")
            cmd = ["gh", "issue", "edit", issue_url, "--add-label", label]
        elif action == "remove_label":
            if not label:
                return ToolResult.from_error("label is required for action=remove_label")
            cmd = ["gh", "issue", "edit", issue_url, "--remove-label", label]
        elif action == "close":
            cmd = ["gh", "issue", "close", issue_url]
        else:
            return ToolResult.from_error(f"Unknown action: {action}")

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
            out = stdout.decode(errors="replace")
            err = stderr.decode(errors="replace")
            if proc.returncode == 0:
                return ToolResult.success(
                    output=out or f"Action '{action}' completed successfully.",
                    data={"action": action, "issue_url": issue_url, "return_code": proc.returncode},
                )
            return ToolResult.from_error(
                f"gh exited with code {proc.returncode}: {err}",
                output=out,
            )
        except FileNotFoundError:
            return ToolResult.from_error("'gh' CLI not found. Install the GitHub CLI to use this tool.")
        except TimeoutError:
            return ToolResult.from_error("gh command timed out")
        except OSError as exc:
            return ToolResult.from_error(f"Error running gh: {exc}")


class GitHubPRTool(BaseTool):
    """Interact with GitHub pull requests via the gh CLI."""

    name = "github_pr"
    description = (
        "Create, view, or update a GitHub pull request using the gh CLI. Requires GITHUB_TOKEN environment variable."
    )
    require_approval = False
    parameters = [
        ToolParameter(
            name="action",
            type="string",
            description="Action: 'create', 'view', 'update_body'.",
            required=True,
            enum=["create", "view", "update_body"],
        ),
        ToolParameter(
            name="repo",
            type="string",
            description="Repository in owner/repo format (used with action=create).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="pr_url",
            type="string",
            description="Full URL or number of the PR (required for action=view or action=update_body).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="title",
            type="string",
            description="PR title (required for action=create).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="body",
            type="string",
            description="PR description body (used for action=create or action=update_body).",
            required=False,
            default="",
        ),
        ToolParameter(
            name="base",
            type="string",
            description="Base branch for the PR (used with action=create). Defaults to 'main'.",
            required=False,
            default="main",
        ),
        ToolParameter(
            name="head",
            type="string",
            description="Head branch for the PR (used with action=create). Defaults to current branch.",
            required=False,
            default="",
        ),
    ]

    async def execute(
        self,
        *,
        action: str,
        repo: str = "",
        pr_url: str = "",
        title: str = "",
        body: str = "",
        base: str = "main",
        head: str = "",
    ) -> ToolResult:
        """Execute a GitHub PR action via gh CLI."""
        token = os.getenv("GITHUB_TOKEN", "")
        if not token:
            return ToolResult.from_error("GITHUB_TOKEN environment variable is not set")

        env = {**os.environ, "GITHUB_TOKEN": token}

        if action == "create":
            if not title:
                return ToolResult.from_error("title is required for action=create")
            cmd = ["gh", "pr", "create", "--title", title, "--base", base]
            if body:
                cmd += ["--body", body]
            if head:
                cmd += ["--head", head]
            if repo:
                cmd += ["--repo", repo]
        elif action == "view":
            if not pr_url:
                return ToolResult.from_error("pr_url is required for action=view")
            cmd = ["gh", "pr", "view", pr_url]
        elif action == "update_body":
            if not pr_url:
                return ToolResult.from_error("pr_url is required for action=update_body")
            cmd = ["gh", "pr", "edit", pr_url, "--body", body]
        else:
            return ToolResult.from_error(f"Unknown action: {action}")

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
            out = stdout.decode(errors="replace")
            err = stderr.decode(errors="replace")
            if proc.returncode == 0:
                return ToolResult.success(
                    output=out or f"Action '{action}' completed successfully.",
                    data={"action": action, "return_code": proc.returncode},
                )
            return ToolResult.from_error(
                f"gh exited with code {proc.returncode}: {err}",
                output=out,
            )
        except FileNotFoundError:
            return ToolResult.from_error("'gh' CLI not found. Install the GitHub CLI to use this tool.")
        except TimeoutError:
            return ToolResult.from_error("gh command timed out")
        except OSError as exc:
            return ToolResult.from_error(f"Error running gh: {exc}")


def register_coding_tools(registry: Any) -> None:
    """Register all coding tools with the given registry.

    Args:
        registry: The ToolRegistry instance.
    """
    tools = [
        ReadTool(),
        WriteTool(),
        EditTool(),
        ApplyPatchTool(),
        GrepTool(),
        GlobTool(),
        ExecTool(),
        ProcessTool(),
        WebFetchTool(),
        GitHubIssueTool(),
        GitHubPRTool(),
    ]
    for tool in tools:
        registry.register(tool)
