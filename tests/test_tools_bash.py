from __future__ import annotations

import subprocess
import time
from pathlib import Path


def test_bash_echo(registry) -> None:
    result = registry.execute("run_bash", {"command": "echo hi"})

    assert result.ok is True
    assert "exit_code: 0" in result.output
    assert "hi" in result.output


def test_bash_nonzero_and_stderr(registry) -> None:
    result = registry.execute("run_bash", {"command": "ls /definitely-not-real-xyz"})

    assert result.ok is True
    assert "exit_code: 0" not in result.output
    assert "stderr" in result.output
    assert "No such file" in result.output


def test_bash_cwd_is_workspace(registry, workspace: Path) -> None:
    result = registry.execute("run_bash", {"command": "pwd"})

    assert result.ok is True
    assert str(workspace.resolve()) in result.output


def test_bash_timeout(registry) -> None:
    started = time.monotonic()

    result = registry.execute(
        "run_bash", {"command": "sleep 10", "timeout": 1}
    )

    elapsed = time.monotonic() - started
    assert result.ok is True
    assert "Timed out" in result.output
    assert elapsed < 3.0


def test_bash_kills_children(registry, workspace: Path) -> None:
    result = registry.execute(
        "run_bash",
        {"command": "sleep 100 & echo $! > child.pid; wait", "timeout": 1},
    )

    assert result.ok is True
    assert "Timed out" in result.output
    pid_file = workspace / "child.pid"
    assert pid_file.exists()
    pid = int(pid_file.read_text(encoding="utf-8").strip())

    ps = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat="],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps.returncode != 0 or "Z" in ps.stdout
