"""Workspace path guards and dangerous-command checks."""

from __future__ import annotations

import re
from pathlib import Path

from .base import ToolError

# Commands that are too dangerous to run unattended.  The list is deliberately
# conservative: false positives are preferable to deleting a home directory.
BASH_DENYLIST: list[str] = [
    # rm -rf / and rm -rf /*
    r"\brm\s+(?:-[a-zA-Z]*[rR][a-zA-Z]*[fF][a-zA-Z]*|-[a-zA-Z]*[fF][a-zA-Z]*[rR][a-zA-Z]*)\s+(?:--no-preserve-root\s+)?/(?:\s|$|\*)",
    # rm -rf ~ or ~/
    r"\brm\s+(?:-[a-zA-Z]*[rR][a-zA-Z]*[fF][a-zA-Z]*|-[a-zA-Z]*[fF][a-zA-Z]*[rR][a-zA-Z]*)\s+~(?:\s|$|/)",
    r"\bsudo\b",
    r"\bmkfs(?:\.[a-zA-Z0-9]+)?\b",
    r"\bdd\b[^\n]*\bif=",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",
    r"\bshutdown\b",
    r"\breboot\b",
    r">\s*/dev/sd[a-zA-Z]",
    r"\bcurl\b[^|;]*\|\s*(?:sh|bash)\b",
    # Redirections that clearly target outside the workspace.
    r"(?:>|>>)\s*\.\./",
    r"(?:>|>>)\s*~/",
    r"(?:>|>>)\s*/etc/",
]


def resolve_in_workspace(path: str | Path, workspace: str | Path) -> Path:
    """Resolve ``path`` and ensure it stays inside ``workspace``.

    Relative paths are interpreted relative to the workspace.  ``~`` and
    symlinks are resolved, so ``../../etc/passwd`` and symlink escapes are
    rejected.
    """

    workspace_path = Path(workspace).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_path / candidate

    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = candidate.absolute()

    if resolved != workspace_path and workspace_path not in resolved.parents:
        raise ToolError(f"Path escapes workspace: {path}")
    return resolved


def check_bash_command(command: str) -> None:
    """Raise :class:`ToolError` when a command matches the denylist."""

    for pattern in BASH_DENYLIST:
        if re.search(pattern, command):
            raise ToolError(f"Command blocked by safety policy: {command!r}")
