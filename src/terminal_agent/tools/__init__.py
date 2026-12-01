"""Built-in tools and the default registry."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from ..config import Settings
from .base import Tool, ToolError, ToolRegistry
from .bash import run_bash
from .files import read_file, write_file

__all__ = [
    "Tool",
    "ToolError",
    "ToolRegistry",
    "build_default_registry",
]


def build_default_registry(settings: Settings) -> ToolRegistry:
    """Build the registry containing read_file, write_file, and run_bash."""

    workspace = Path(settings.workspace).expanduser().resolve()
    try:
        workspace.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"Could not create workspace {workspace}: {exc}") from exc
    if not workspace.is_dir():
        raise ToolError(f"Workspace is not a directory: {workspace}")

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="read_file",
            description=(
                "Read a text file from the workspace. Returns line-numbered content. "
                "Use start_line and end_line for large files."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to read (1-based, inclusive).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to read (1-based, inclusive).",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=partial(read_file, workspace=workspace),
            needs_confirmation=False,
        )
    )

    registry.register(
        Tool(
            name="write_file",
            description=(
                "Write text to a file in the workspace. Creates parent directories. "
                "mode is 'overwrite' or 'append'."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to the workspace root.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text to write.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["overwrite", "append"],
                        "description": "Whether to overwrite or append. Defaults to overwrite.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=partial(write_file, workspace=workspace),
            needs_confirmation=True,
        )
    )

    registry.register(
        Tool(
            name="run_bash",
            description=(
                "Run a non-interactive shell command in the workspace. Returns the "
                "exit code, stdout, and stderr. Dangerous commands are blocked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to run.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Optional timeout in seconds.",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            handler=partial(run_bash, workspace=workspace),
            needs_confirmation=True,
        )
    )

    return registry
