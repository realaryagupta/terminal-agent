"""File tools: read_file and write_file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import ToolError
from .safety import resolve_in_workspace

MAX_FILE_BYTES = 5 * 1024 * 1024


def _workspace_path(workspace: str | Path | None) -> Path:
    return Path(workspace).expanduser().resolve() if workspace else Path.cwd().resolve()


def _display_path(path: Path, workspace: Path) -> str:
    try:
        return str(path.relative_to(workspace))
    except ValueError:
        return str(path)


def _as_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{name} must be an integer") from exc


def read_file(
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    *,
    workspace: str | Path | None = None,
) -> str:
    """Read a text file and return line-numbered content."""

    workspace_path = _workspace_path(workspace)
    resolved = resolve_in_workspace(path, workspace_path)
    display = _display_path(resolved, workspace_path)

    if not resolved.exists():
        raise ToolError(f"File not found: {display}")
    if resolved.is_dir():
        raise ToolError(f"Is a directory: {display}")
    if not resolved.is_file():
        raise ToolError(f"Not a regular file: {display}")

    try:
        with resolved.open("rb") as handle:
            head = handle.read(8192)
    except OSError as exc:
        raise ToolError(f"Could not read {display}: {exc}") from exc
    if b"\x00" in head:
        raise ToolError(f"Binary file not supported: {display}")

    start = _as_int(start_line, "start_line")
    end = _as_int(end_line, "end_line")
    if start is not None and start < 1:
        raise ToolError("start_line must be at least 1")
    if end is not None and end < 1:
        raise ToolError("end_line must be at least 1")
    if start is not None and end is not None and start > end:
        raise ToolError("start_line must be less than or equal to end_line")

    size = resolved.stat().st_size
    if size > MAX_FILE_BYTES and start is None and end is None:
        raise ToolError(
            f"File too large ({size} bytes): {display}. "
            "Provide start_line and end_line to read a range."
        )

    first = start or 1
    last = end
    lines: list[str] = []
    try:
        with resolved.open("r", encoding="utf-8", errors="replace") as handle:
            for number, line in enumerate(handle, start=1):
                if number < first:
                    continue
                if last is not None and number > last:
                    break
                text = line.rstrip("\r\n")
                lines.append(f"{number:5d}│ {text}")
    except OSError as exc:
        raise ToolError(f"Could not read {display}: {exc}") from exc

    return "\n".join(lines)


def write_file(
    path: str,
    content: str,
    mode: str = "overwrite",
    *,
    workspace: str | Path | None = None,
) -> str:
    """Write text to a file, creating parent directories as needed."""

    workspace_path = _workspace_path(workspace)
    resolved = resolve_in_workspace(path, workspace_path)
    display = _display_path(resolved, workspace_path)

    if resolved.exists() and resolved.is_dir():
        raise ToolError(f"Is a directory: {display}")
    if mode not in {"overwrite", "append"}:
        raise ToolError("mode must be 'overwrite' or 'append'")

    text = "" if content is None else str(content)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("a" if mode == "append" else "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as exc:
        raise ToolError(f"Could not write {display}: {exc}") from exc

    return f"Wrote {len(text.encode('utf-8'))} bytes to {display}"
