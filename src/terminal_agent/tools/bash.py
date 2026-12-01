"""The run_bash tool."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

from .base import ToolError
from .safety import check_bash_command


def _format_result(exit_code: int, stdout: str, stderr: str) -> str:
    return (
        f"exit_code: {exit_code}\n"
        "--- stdout ---\n"
        f"{stdout}\n"
        "--- stderr ---\n"
        f"{stderr}"
    )


def run_bash(
    command: str,
    timeout: int | float | None = None,
    *,
    workspace: str | Path | None = None,
) -> str:
    """Run a shell command in the workspace and capture its output."""

    if not isinstance(command, str) or not command.strip():
        raise ToolError("command must be a non-empty string")

    check_bash_command(command)

    workspace_path = (
        Path(workspace).expanduser().resolve() if workspace else Path.cwd().resolve()
    )
    if not workspace_path.exists():
        raise ToolError(f"Workspace does not exist: {workspace_path}")
    if not workspace_path.is_dir():
        raise ToolError(f"Workspace is not a directory: {workspace_path}")

    if timeout is None:
        timeout = 60
    try:
        timeout_value = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ToolError("timeout must be a number") from exc
    if timeout_value <= 0:
        raise ToolError("timeout must be greater than zero")

    env = os.environ.copy()
    env.setdefault("PAGER", "cat")
    env.setdefault("GIT_PAGER", "cat")

    kwargs: dict[str, object] = {}
    if os.name != "nt":
        kwargs["start_new_session"] = True

    process = subprocess.Popen(
        command,
        shell=True,
        cwd=str(workspace_path),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        **kwargs,
    )

    try:
        stdout, stderr = process.communicate(timeout=timeout_value)
    except subprocess.TimeoutExpired:
        _kill_process_group(process)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return (
            f"Timed out after {timeout_value:g}s\n"
            + _format_result(-1, stdout, stderr)
        )

    return _format_result(process.returncode, stdout, stderr)


def _kill_process_group(process: subprocess.Popen[str]) -> None:
    if os.name != "nt":
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        process.kill()
    except OSError:
        pass
