from __future__ import annotations

from pathlib import Path

import pytest

from terminal_agent.tools import files as files_module


def test_read_with_line_numbers(registry, workspace: Path) -> None:
    (workspace / "notes.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")

    result = registry.execute("read_file", {"path": "notes.txt"})

    assert result.ok is True
    assert "1│ one" in result.output
    assert "2│ two" in result.output
    assert "3│ three" in result.output


def test_read_line_range(registry, workspace: Path) -> None:
    (workspace / "notes.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    result = registry.execute(
        "read_file", {"path": "notes.txt", "start_line": 2, "end_line": 3}
    )

    assert result.ok is True
    assert "2│ two" in result.output
    assert "3│ three" in result.output
    assert "1│ one" not in result.output
    assert "4│ four" not in result.output


def test_read_missing(registry) -> None:
    result = registry.execute("read_file", {"path": "missing.txt"})

    assert result.ok is False
    assert "not found" in result.output.lower()


def test_read_directory(registry, workspace: Path) -> None:
    (workspace / "subdir").mkdir()

    result = registry.execute("read_file", {"path": "subdir"})

    assert result.ok is False
    assert "directory" in result.output.lower()


def test_read_binary(registry, workspace: Path) -> None:
    (workspace / "data.bin").write_bytes(b"abc\x00def")

    result = registry.execute("read_file", {"path": "data.bin"})

    assert result.ok is False
    assert "binary" in result.output.lower()


def test_read_large_file_requires_range(
    registry, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files_module, "MAX_FILE_BYTES", 10)
    (workspace / "large.txt").write_text("0123456789ABCDEF", encoding="utf-8")

    without_range = registry.execute("read_file", {"path": "large.txt"})
    with_range = registry.execute(
        "read_file", {"path": "large.txt", "start_line": 1, "end_line": 1}
    )

    assert without_range.ok is False
    assert "too large" in without_range.output.lower()
    assert with_range.ok is True
    assert "0123456789ABCDEF" in with_range.output


def test_write_creates_nested_dirs(registry, workspace: Path) -> None:
    result = registry.execute(
        "write_file", {"path": "a/b/c.txt", "content": "hello"}
    )

    target = workspace / "a" / "b" / "c.txt"
    assert result.ok is True
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "hello"
    assert "Wrote 5 bytes" in result.output


def test_write_append(registry, workspace: Path) -> None:
    target = workspace / "log.txt"
    target.write_text("a", encoding="utf-8")

    result = registry.execute(
        "write_file", {"path": "log.txt", "content": "b", "mode": "append"}
    )

    assert result.ok is True
    assert target.read_text(encoding="utf-8") == "ab"


def test_write_outside_workspace_blocked(registry, workspace: Path) -> None:
    outside = workspace.parent / "escape.txt"

    result = registry.execute(
        "write_file", {"path": "../escape.txt", "content": "nope"}
    )

    assert result.ok is False
    assert "escapes workspace" in result.output
    assert not outside.exists()
