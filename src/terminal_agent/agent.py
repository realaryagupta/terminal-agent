"""The single-agent tool-calling loop."""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from .config import Settings
from .llm import AssistantMessage, LLMClient, ToolCall, Usage
from .tools.base import ToolError, ToolRegistry, ToolResult

EventCallback = Callable[[dict[str, Any]], None]
ConfirmCallback = Callable[[ToolCall], bool]


class Agent:
    """Runs a conversation turn, calling tools until the model answers."""

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        settings: Settings,
        *,
        confirm: ConfirmCallback | None = None,
        on_event: EventCallback | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools_enabled: bool = True,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.settings = settings
        self.confirm = confirm or (lambda _call: True)
        self.on_event = on_event or (lambda _event: None)
        self.messages = messages if messages is not None else []
        self.tools_enabled = tools_enabled
        self.total_usage = Usage()
        self.turn_usage = Usage()
        self.last_usage = Usage()

    def run_turn(self, user_input: str) -> str:
        """Run one user turn and return the final assistant text."""

        self.turn_usage = Usage()
        self.last_usage = Usage()
        self.messages.append({"role": "user", "content": user_input})

        current_calls: list[ToolCall] = []
        responded: set[str] = set()

        try:
            for step in range(self.settings.max_steps):
                current_calls = []
                responded = set()

                tools = self.registry.schemas() if self.tools_enabled else None
                self._emit({"type": "llm_start"})
                try:
                    reply = self.llm.chat(self.messages, tools)
                finally:
                    self._emit({"type": "llm_end"})
                self._record_usage(reply.usage)

                # Some providers omit ids; make the tool messages valid.
                for index, call in enumerate(reply.tool_calls):
                    if not call.id:
                        call.id = f"call_{step}_{index}"

                self.messages.append(reply.to_message_dict())

                if not reply.tool_calls:
                    return reply.content or ""

                current_calls = list(reply.tool_calls)
                for call in current_calls:
                    parsed_args: dict[str, Any] | None = None
                    parse_error: str | None = None
                    try:
                        parsed_args = parse_tool_args(call.arguments_json)
                        call.parsed_args = parsed_args
                    except ToolError as exc:
                        parse_error = str(exc)

                    self._emit(
                        {
                            "type": "tool_call",
                            "call": call,
                            "args": parsed_args,
                            "error": parse_error,
                        }
                    )

                    started = time.monotonic()
                    if parse_error is not None:
                        result = ToolResult(False, f"Error: {parse_error}")
                    else:
                        result = self._execute_tool(call, parsed_args or {})
                    duration = time.monotonic() - started

                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": result.output,
                        }
                    )
                    responded.add(call.id)
                    self._emit(
                        {
                            "type": "tool_result",
                            "call": call,
                            "result": result,
                            "duration": duration,
                        }
                    )

            return (
                f"Stopped: reached max steps ({self.settings.max_steps}). "
                "The task may be incomplete."
            )
        except KeyboardInterrupt:
            # Every tool_call_id the API has seen needs a matching tool message.
            for call in current_calls:
                if call.id not in responded:
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": "Cancelled by user",
                        }
                    )
                    responded.add(call.id)
            self.messages.append(
                {"role": "assistant", "content": "Cancelled by user."}
            )
            self._emit({"type": "cancelled"})
            return "Cancelled by user."

    def _execute_tool(self, call: ToolCall, args: dict[str, Any]) -> ToolResult:
        tool = self.registry.get(call.name)
        if tool is None:
            return self.registry.execute(call.name, args)
        if tool.needs_confirmation:
            try:
                approved = bool(self.confirm(call))
            except Exception as exc:  # noqa: BLE001 - a confirmation UI must not crash the agent
                return ToolResult(False, f"Confirmation failed: {exc}")
            if not approved:
                return ToolResult(False, "User denied this action.")
        return self.registry.execute(call.name, args)

    def _record_usage(self, usage: Usage | None) -> None:
        if usage is None:
            return
        self.last_usage = usage
        self.turn_usage = self.turn_usage + usage
        self.total_usage = self.total_usage + usage

    def _emit(self, event: dict[str, Any]) -> None:
        try:
            self.on_event(event)
        except Exception:
            # Observability must never break the turn.
            pass


def parse_tool_args(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    """Parse model-supplied tool arguments, tolerating common DeepSeek quirks."""

    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw

    text = str(raw).strip()
    if not text:
        return {}

    # DeepSeek sometimes wraps JSON in a markdown code fence.
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolError(
            f"invalid JSON arguments: {exc.msg} at line {exc.lineno} column {exc.colno}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ToolError("tool arguments must be a JSON object")
    return parsed
