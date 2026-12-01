"""Command-line interface for terminal-agent."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from . import __version__
from .agent import Agent, parse_tool_args
from .config import ConfigError, Settings, load_settings
from .llm import AssistantMessage, LLMClient, LLMError, OpenAICompatClient, ToolCall, Usage
from .logging import SessionLogger
from .prompts import build_system_prompt
from .tools import build_default_registry
from .tools.base import ToolError, ToolRegistry

_PROMPT_STYLE = Style.from_dict(
    {
        "prompt.name": "ansiblue bold",
        "prompt.folder": "ansigray",
        "prompt.arrow": "ansiblue bold",
    }
)


class TerminalAgentCLI:
    """A testable terminal REPL around the single-agent tool loop."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        *,
        registry: ToolRegistry | None = None,
        input_func: Callable[[], str] | None = None,
        console: Console | None = None,
        error_console: Console | None = None,
        logger: SessionLogger | None = None,
        auto_approve: bool | None = None,
        interactive: bool = True,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.registry = registry or build_default_registry(settings)
        self.input_func = input_func
        self.console = console or Console()
        self.error_console = error_console or Console(stderr=True)
        self.auto_approve = (
            settings.auto_approve if auto_approve is None else auto_approve
        )
        self.interactive = interactive
        self.always_approve: set[str] = set()
        self.tools_enabled = True

        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": build_system_prompt(settings, self.registry),
            }
        ]
        self.logger = logger or SessionLogger(
            settings.workspace, api_key=settings.api_key
        )
        self.agent = Agent(
            llm,
            self.registry,
            settings,
            confirm=self._confirm,
            on_event=self._on_agent_event,
            messages=self.messages,
        )
        self.logger.log({"type": "message", "message": self.messages[0]})
        self._session: PromptSession[str] | None = None
        self._status: Any | None = None

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def run_repl(self) -> int:
        self._print_banner()
        self._probe_tools()
        self._make_session()

        while True:
            try:
                text = self._read_input().strip()
            except KeyboardInterrupt:
                self.error_console.print("[yellow]Cancelled.[/yellow]")
                continue
            except EOFError:
                break

            if not text:
                continue

            if text.startswith("/"):
                if self._handle_command(text):
                    break
                continue

            try:
                answer = self.run_turn(text)
            except KeyboardInterrupt:
                self.error_console.print("[yellow]Cancelled.[/yellow]")
                continue
            except LLMError as exc:
                self.error_console.print(f"[red]Error:[/red] {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - never show a traceback to the user
                self.error_console.print(f"[red]Unexpected error:[/red] {exc}")
                continue

            self._print_answer(answer)

        return 0

    def run_one_shot(self, text: str) -> int:
        self._print_banner()
        self._probe_tools()
        try:
            answer = self.run_turn(text)
        except KeyboardInterrupt:
            self.error_console.print("[yellow]Cancelled.[/yellow]")
            return 130
        except LLMError as exc:
            self.error_console.print(f"[red]Error:[/red] {exc}")
            return 1
        except Exception as exc:  # noqa: BLE001 - never show a traceback to the user
            self.error_console.print(f"[red]Unexpected error:[/red] {exc}")
            return 1

        self._print_answer(answer)
        return 0

    def run_turn(self, text: str) -> str:
        """Run one turn through the agent and log the resulting messages."""

        self.logger.log({"type": "turn_start", "input": text})
        start = len(self.messages)
        started = time.monotonic()
        try:
            answer = self.agent.run_turn(text)
        except LLMError as exc:
            self._stop_status()
            self.logger.log({"type": "error", "error": str(exc)})
            self._log_new_messages(start)
            raise
        finally:
            self._stop_status()
        duration = time.monotonic() - started
        self._log_new_messages(start)
        self.logger.log(
            {
                "type": "turn_end",
                "answer": answer,
                "duration": duration,
                "usage": _usage_dict(self.agent.turn_usage),
                "total_usage": _usage_dict(self.agent.total_usage),
            }
        )
        self._print_usage_line()
        return answer

    # ------------------------------------------------------------------
    # Commands and display
    # ------------------------------------------------------------------
    def _handle_command(self, text: str) -> bool:
        """Handle a slash command. Return True to leave the REPL."""

        parts = text.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in {"/exit", "/quit"}:
            return True
        if command == "/reset":
            self._reset_history()
            return False
        if command == "/help":
            self._print_help()
            return False
        if command == "/model":
            if argument:
                self._set_model(argument)
            else:
                self.console.print(f"[dim]Model: {self.llm.model}[/dim]")
            return False
        if command == "/history":
            self._print_history()
            return False
        if command == "/usage":
            self._print_usage()
            return False
        if command == "/tools":
            self._print_tools()
            return False
        if command in {"/workspace", "/cd"}:
            if argument:
                self._set_workspace(argument)
            else:
                self.console.print(
                    f"[dim]Workspace: {self.settings.workspace}[/dim]"
                )
            return False

        self.error_console.print(
            f"[yellow]Unknown command:[/yellow] {command}. Type /help for commands."
        )
        return False

    def _reset_history(self) -> None:
        self.messages.clear()
        self.messages.append(
            {
                "role": "system",
                "content": build_system_prompt(
                    self.settings, self.registry if self.tools_enabled else None
                ),
            }
        )
        self.console.print("[dim]History cleared.[/dim]")
        self.logger.log({"type": "reset"})

    def _set_model(self, model: str) -> None:
        self.llm.set_model(model)
        self.settings = replace(self.settings, model=model)
        self.agent.settings = self.settings
        self.console.print(f"[dim]Model set to {model}.[/dim]")
        self._probe_tools()

    def _set_workspace(self, path: str) -> None:
        new_path = Path(path).expanduser().resolve()
        try:
            registry = build_default_registry(
                replace(self.settings, workspace=new_path)
            )
        except ToolError as exc:
            self.error_console.print(f"[red]Could not switch workspace:[/red] {exc}")
            return

        self.settings = replace(self.settings, workspace=new_path)
        self.registry = registry
        self.agent.registry = registry
        self.agent.settings = self.settings
        self.messages[0]["content"] = build_system_prompt(
            self.settings, self.registry if self.tools_enabled else None
        )
        self.console.print(f"[dim]Workspace set to {new_path}[/dim]")
        self.console.print(
            "[dim]Tools now operate there. Use /reset to clear old paths "
            "from the conversation.[/dim]"
        )
        self.logger.log({"type": "workspace", "workspace": str(new_path)})

    def _print_help(self) -> None:
        self.console.print(
            "\n".join(
                [
                    "[bold]Commands[/bold]",
                    "  /help              show this help",
                    "  /reset             clear conversation history",
                    "  /model [slug]      show or change the model",
                    "  /workspace [path]  show or change the workspace (/cd alias)",
                    "  /tools             list available tools",
                    "  /history           show conversation roles",
                    "  /usage             show token usage",
                    "  /exit, /quit       leave the agent",
                    "",
                    "Ctrl-C cancels the current input or turn. Ctrl-D exits.",
                ]
            )
        )

    def _print_history(self) -> None:
        if len(self.messages) == 1:
            self.console.print("[dim]No conversation history.[/dim]")
            return
        for message in self.messages:
            role = str(message.get("role", "?"))
            content = message.get("content") or ""
            if role == "assistant" and message.get("tool_calls"):
                names = [
                    call.get("function", {}).get("name", "?")
                    for call in message["tool_calls"]
                ]
                content = f"tool_calls: {', '.join(names)}"
            text = str(content).replace("\n", " ")
            if len(text) > 120:
                text = text[:117] + "..."
            self.console.print(f"[dim]{role:>9}:[/dim] {text}")

    def _print_usage(self) -> None:
        last = self.agent.turn_usage
        total = self.agent.total_usage
        self.console.print(
            f"[dim]Last turn: {last.prompt_tokens} in / {last.completion_tokens} out. "
            f"Session: {total.prompt_tokens} in / {total.completion_tokens} out "
            f"({total.total_tokens} total).[/dim]"
        )

    def _print_tools(self) -> None:
        if not self.tools_enabled:
            self.console.print(
                "[yellow]Tools are disabled for this model; chat-only mode.[/yellow]"
            )
            return
        for name in self.registry.names():
            tool = self.registry.get(name)
            if tool is None:
                continue
            confirmation = " (requires confirmation)" if tool.needs_confirmation else ""
            self.console.print(f"[bold]{name}[/bold]{confirmation}: {tool.description}")

    def _print_banner(self) -> None:
        name = self.settings.agent_name
        folder = self._workspace_label()
        self.error_console.print(
            Panel.fit(
                f"[bold blue]{name}[/bold blue] [dim]v{__version__}[/dim]\n"
                f"[dim]{self.llm.model} @ {self.settings.host}[/dim]\n"
                f"[dim]workspace: {folder}  ({self.settings.workspace})[/dim]",
                border_style="blue",
                padding=(0, 2),
            )
        )

    def _print_answer(self, text: str) -> None:
        if text.strip():
            self.console.print(Markdown(text))
        else:
            self.console.print("[dim]No response.[/dim]")

    def _print_usage_line(self) -> None:
        usage = self.agent.turn_usage
        if usage.total_tokens or usage.prompt_tokens or usage.completion_tokens:
            self.error_console.print(
                f"[dim]tokens: {usage.prompt_tokens} in / "
                f"{usage.completion_tokens} out[/dim]"
            )

    def _on_agent_event(self, event: dict[str, Any]) -> None:
        self.logger.log(event)
        kind = event.get("type")
        if kind == "llm_start":
            self._start_status()
        elif kind == "llm_end":
            self._stop_status()
        elif kind == "tool_call":
            call = event.get("call")
            args = event.get("args") or {}
            error = event.get("error")
            if error:
                self.error_console.print(f"[red]tool argument error:[/red] {error}")
            elif isinstance(call, ToolCall):
                self.console.print(
                    f"[bold blue]⚙️  {self._format_tool_call(call, args)}[/bold blue]"
                )
        elif kind == "tool_result":
            result = event.get("result")
            if result is not None:
                prefix = "✓" if result.ok else "✗"
                preview = _first_lines(result.output, 8)
                style = "dim" if result.ok else "red"
                self.console.print(f"[{style}]{prefix} {preview}[/{style}]")
        elif kind == "cancelled":
            self._stop_status()
            self.error_console.print("[yellow]Turn cancelled.[/yellow]")

    def _start_status(self) -> None:
        if not self.console.is_terminal or self._status is not None:
            return
        self._status = self.console.status("[dim]Thinking…[/dim]", spinner="dots")
        self._status.start()

    def _stop_status(self) -> None:
        if self._status is None:
            return
        try:
            self._status.stop()
        finally:
            self._status = None

    def _format_tool_call(self, call: ToolCall, args: dict[str, Any]) -> str:
        if call.name == "read_file":
            return f'read_file(path={json.dumps(args.get("path", ""))})'
        if call.name == "write_file":
            return f'write_file(path={json.dumps(args.get("path", ""))})'
        if call.name == "run_bash":
            return f'run_bash(command={json.dumps(args.get("command", ""))})'
        return f"{call.name}({json.dumps(args, ensure_ascii=False)})"

    # ------------------------------------------------------------------
    # Confirmation and input plumbing
    # ------------------------------------------------------------------
    def _confirm(self, call: ToolCall) -> bool:
        if self.auto_approve or call.name in self.always_approve:
            return True
        if not self.interactive:
            return False

        args = call.parsed_args
        if args is None:
            try:
                args = parse_tool_args(call.arguments_json)
            except ToolError:
                args = {}
        self._show_confirmation(call, args)

        try:
            answer = self._read_confirmation().strip().lower()
        except (EOFError, KeyboardInterrupt):
            self.error_console.print("[yellow]Cancelled.[/yellow]")
            return False

        if answer in {"y", "yes"}:
            return True
        if answer in {"a", "always"}:
            self.always_approve.add(call.name)
            return True
        return False

    def _show_confirmation(self, call: ToolCall, args: dict[str, Any]) -> None:
        if call.name == "write_file":
            path = args.get("path", "?")
            content = str(args.get("content", ""))
            self.console.print(f"[bold yellow]write_file[/bold yellow] {path}")
            preview = "\n".join(content.splitlines()[:20])
            if preview:
                self.console.print(
                    Panel(preview, title="preview", border_style="dim")
                )
        elif call.name == "run_bash":
            command = args.get("command", "")
            self.console.print(f"[bold yellow]run_bash[/bold yellow] {command}")
        else:
            self.console.print(
                f"[bold yellow]{call.name}[/bold yellow] "
                f"{json.dumps(args, ensure_ascii=False)}"
            )

    def _read_confirmation(self) -> str:
        if self.input_func is not None:
            return self.input_func()
        if self._session is not None:
            return self._session.prompt("Approve? [y/N/a] ")
        return input("Approve? [y/N/a] ")

    def _read_input(self) -> str:
        if self.input_func is not None:
            return self.input_func()
        assert self._session is not None
        return self._session.prompt(self._prompt_text())

    def _workspace_label(self) -> str:
        workspace = Path(self.settings.workspace)
        return workspace.name or str(workspace)

    def _prompt_text(self) -> FormattedText:
        name = self.settings.agent_name
        folder = self._workspace_label()
        return FormattedText(
            [
                ("class:prompt.name", name),
                ("class:prompt.folder", f" ({folder})"),
                ("class:prompt.arrow", " ❯ "),
            ]
        )

    def _make_session(self) -> None:
        if self.input_func is not None:
            return
        history_path = Path(self.settings.workspace) / ".agent" / "history"
        history = None
        try:
            history_path.parent.mkdir(parents=True, exist_ok=True)
            history = FileHistory(str(history_path))
        except OSError:
            history = None
        self._session = PromptSession(history=history, style=_PROMPT_STYLE)

    def _probe_tools(self) -> None:
        try:
            supported = self.llm.check_tool_support()
        except LLMError as exc:
            self.error_console.print(
                f"[yellow]Warning: could not verify tool support: {exc}[/yellow]"
            )
            return

        self.tools_enabled = bool(supported)
        self.agent.tools_enabled = self.tools_enabled
        if not supported:
            self.error_console.print(
                "[yellow]Warning: model does not support tool calling; "
                "continuing in chat-only mode.[/yellow]"
            )
            self.messages[0]["content"] = build_system_prompt(self.settings, None)
        else:
            self.messages[0]["content"] = build_system_prompt(
                self.settings, self.registry
            )

    def _log_new_messages(self, start: int) -> None:
        for message in self.messages[start:]:
            self.logger.log({"type": "message", "message": message})


def _usage_dict(usage: Usage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _first_lines(text: str, count: int) -> str:
    lines = str(text).splitlines()
    preview = "\n".join(lines[:count])
    if len(lines) > count:
        preview += " ..."
    return preview


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="A terminal AI agent with read_file, write_file, and run_bash tools.",
    )
    parser.add_argument("--version", action="store_true", help="print the version")
    parser.add_argument("--prompt", metavar="TEXT", help="run one turn and exit")
    parser.add_argument(
        "--yes", action="store_true", help="auto-approve tool actions (dangerous)"
    )
    parser.add_argument("--model", metavar="SLUG", help="override LLM_MODEL")
    parser.add_argument("--base-url", metavar="URL", help="override LLM_BASE_URL")
    parser.add_argument(
        "--workspace", metavar="PATH", help="override AGENT_WORKSPACE"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    llm: LLMClient | None = None,
    input_func: Callable[[], str] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"terminal-agent {__version__}")
        return 0

    overrides: dict[str, Any] = {}
    if args.model:
        overrides["model"] = args.model
    if args.base_url:
        overrides["base_url"] = args.base_url
    if args.workspace:
        overrides["workspace"] = args.workspace

    try:
        settings = load_settings(overrides=overrides)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if llm is None:
        llm = OpenAICompatClient(settings)
    else:
        llm.set_model(settings.model)

    try:
        cli = TerminalAgentCLI(
            settings,
            llm,
            input_func=input_func,
            auto_approve=args.yes or settings.auto_approve,
            interactive=args.prompt is None,
        )
    except ToolError as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1

    if args.prompt is not None:
        return cli.run_one_shot(args.prompt)
    return cli.run_repl()
