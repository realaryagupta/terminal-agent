"""Tool primitives and the registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

MAX_TOOL_OUTPUT = 20_000


class ToolError(Exception):
    """A tool-level error that is safe to show to the model and the user."""


@dataclass
class ToolResult:
    ok: bool
    output: str


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    needs_confirmation: bool = False


def _truncate_output(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT:
        return text
    half = MAX_TOOL_OUTPUT // 2
    head = text[:half]
    tail = text[-half:]
    omitted = len(text) - MAX_TOOL_OUTPUT
    marker = f"\n[... truncated {omitted} chars ...]\n"
    return head + marker + tail


class ToolRegistry:
    """A small registry of callable tools."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for tool in self._tools.values():
            parameters = dict(tool.parameters)
            parameters.setdefault("type", "object")
            parameters.setdefault("properties", {})
            parameters.setdefault("required", [])
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": parameters,
                    },
                }
            )
        return schemas

    def subset(self, names: list[str]) -> "ToolRegistry":
        registry = ToolRegistry()
        for name in names:
            tool = self._tools.get(name)
            if tool is not None:
                registry.register(tool)
        return registry

    def execute(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        tool = self.get(name)
        if tool is None:
            return ToolResult(False, f"Unknown tool: {name}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return ToolResult(False, f"Tool arguments must be an object, got {type(args).__name__}")
        try:
            result = tool.handler(**args)
            if isinstance(result, ToolResult):
                return ToolResult(result.ok, _truncate_output(result.output))
            output = "" if result is None else str(result)
            return ToolResult(True, _truncate_output(output))
        except Exception as exc:  # noqa: BLE001 - a tool must never crash the agent
            return ToolResult(False, f"Error: {exc}")
