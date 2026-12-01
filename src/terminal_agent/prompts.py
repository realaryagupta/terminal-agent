"""System prompt construction."""

from __future__ import annotations

import platform
from datetime import date
from typing import Any

from .config import Settings


def build_system_prompt(settings: Settings, registry: Any | None = None) -> str:
    """Build the system prompt for a session.

    ``registry`` is optional and may be a ToolRegistry (or any object with a
    ``schemas()`` method).  The prompt stays useful in chat-only mode.
    """

    tool_lines: list[str] = []
    if registry is not None:
        try:
            schemas = registry.schemas()
        except Exception:
            schemas = []
        for schema in schemas:
            function = schema.get("function", {})
            name = function.get("name", "tool")
            description = function.get("description", "")
            tool_lines.append(f"- {name}: {description}")

    if tool_lines:
        tools_section = "Available tools:\n" + "\n".join(tool_lines)
        tool_rules = (
            "Use read_file and write_file for file operations; use run_bash for commands. "
            "Read a file before modifying it when practical. "
            "Keep bash commands non-interactive. "
            "When you have enough information, answer directly without calling a tool."
        )
    else:
        tools_section = "No tools are available in this session."
        tool_rules = "Answer directly using the conversation context."

    return f"""You are terminal-agent, a helpful AI coding agent running in the user's terminal.

Environment:
- Workspace: {settings.workspace}
- Operating system: {platform.system()} {platform.release()}
- Current date: {date.today().isoformat()}

{tools_section}

Rules:
- You may only access files inside the workspace shown above.
- Never attempt to read or write outside the workspace.
- {tool_rules}
- Be concise. Explain briefly what you are doing before using tools.
- If a request is ambiguous or destructive, ask the user before acting.
- Do not claim a tool succeeded unless you saw its result.
"""
