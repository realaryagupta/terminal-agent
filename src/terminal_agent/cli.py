"""Command-line interface for terminal-agent."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.markdown import Markdown

from . import __version__
from .config import ConfigError, Settings, load_settings
from .llm import AssistantMessage, LLMClient, LLMError, OpenAICompatClient, Usage
from .prompts import build_system_prompt


class TerminalAgentCLI:
    """A small, testable chat REPL."""

    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        *,
        input_func: Callable[[], str] | None = None,
        console: Console | None = None,
        error_console: Console | None = None,
        auto_approve: bool | None = None,
        interactive: bool = True,
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.input_func = input_func
        self.console = console or Console()
        self.error_console = error_console or Console(stderr=True)
        self.auto_approve = (
            settings.auto_approve if auto_approve is None else auto_approve
        )
        self.interactive = interactive
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(settings)}
        ]
        self.total_usage = Usage()
        self._session: PromptSession[str] | None = None

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------
    def run_repl(self) -> int:
        self._print_banner()
        self._probe_tools()
        session = self._make_session()

        while True:
            try:
                text = self._read_input(session)
            except KeyboardInterrupt:
                self.error_console.print("[yellow]Cancelled.[/yellow]")
                continue
            except EOFError:
                break

            text = text.strip()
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

        self._print_answer(answer)
        return 0

    def run_turn(self, text: str) -> str:
        """Run one chat turn and return the assistant's final text."""

        self.messages.append({"role": "user", "content": text})
        try:
            reply = self.llm.chat(self.messages, tools=None)
        except KeyboardInterrupt:
            # Leave a clean conversation for the next turn.
            self.messages.pop()
            raise
        except LLMError:
            self.messages.pop()
            raise

        self._add_usage(reply)
        self.messages.append(reply.to_message_dict())
        return reply.content or ""

    # ------------------------------------------------------------------
    # Commands and display
    # ------------------------------------------------------------------
    def _handle_command(self, text: str) -> bool:
        """Handle a slash command. Return True when the REPL should exit."""

        parts = text.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""

        if command in {"/exit", "/quit"}:
            return True
        if command == "/reset":
            self.messages = [
                {"role": "system", "content": build_system_prompt(self.settings)}
            ]
            self.console.print("[dim]History cleared.[/dim]")
            return False
        if command == "/help":
            self._print_help()
            return False
        if command == "/model":
            if argument:
                self.llm.set_model(argument)
                self.settings = replace(self.settings, model=argument)
                self.console.print(f"[dim]Model set to {argument}.[/dim]")
                self._probe_tools()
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
            self.console.print("[dim]No tools are available in this phase.[/dim]")
            return False

        self.error_console.print(
            f"[yellow]Unknown command:[/yellow] {command}. Type /help for commands."
        )
        return False

    def _print_help(self) -> None:
        self.console.print(
            "\n".join(
                [
                    "[bold]Commands[/bold]",
                    "  /help          show this help",
                    "  /reset         clear conversation history",
                    "  /model [slug]  show or change the model",
                    "  /history       show conversation roles",
                    "  /usage         show token usage",
                    "  /tools         list available tools",
                    "  /exit, /quit   leave the agent",
                    "  Ctrl-C         cancel the current input or turn",
                    "  Ctrl-D         leave the agent",
                ]
            )
        )

    def _print_history(self) -> None:
        if len(self.messages) <= 1:
            self.console.print("[dim]No conversation history.[/dim]")
            return
        for message in self.messages:
            role = message.get("role", "?")
            content = message.get("content") or ""
            content = str(content).replace("\n", " ")
            if len(content) > 120:
                content = content[:117] + "..."
            self.console.print(f"[dim]{role:>9}:[/dim] {content}")

    def _print_usage(self) -> None:
        usage = self.total_usage
        self.console.print(
            f"[dim]Tokens: {usage.prompt_tokens} in / "
            f"{usage.completion_tokens} out / {usage.total_tokens} total[/dim]"
        )

    def _print_banner(self) -> None:
        self.error_console.print(
            f"[bold]terminal-agent[/bold] {__version__} — "
            f"{self.llm.model} @ {self.settings.host}"
        )

    def _print_answer(self, text: str) -> None:
        if text.strip():
            self.console.print(Markdown(text))
        else:
            self.console.print("[dim](no response)[/dim]")

    def _probe_tools(self) -> None:
        try:
            supported = self.llm.check_tool_support()
        except LLMError as exc:
            self.error_console.print(
                f"[yellow]Warning:[/yellow] could not verify tool support: {exc}"
            )
            return
        if not supported:
            self.error_console.print(
                "[yellow]Warning:[/yellow] model does not support tool calling; "
                "continuing in chat-only mode."
            )

    def _add_usage(self, message: AssistantMessage) -> None:
        if message.usage is not None:
            self.total_usage = self.total_usage + message.usage

    # ------------------------------------------------------------------
    # Input plumbing
    # ------------------------------------------------------------------
    def _make_session(self) -> PromptSession[str] | None:
        if self.input_func is not None:
            return None
        history_path = Path(self.settings.workspace) / ".agent" / "history"
        history = None
        try:
            history_path.parent.mkdir(parents=True, exist_ok=True)
            history = FileHistory(str(history_path))
        except OSError:
            history = None
        self._session = PromptSession(history=history)
        return self._session

    def _read_input(self, session: PromptSession[str] | None) -> str:
        if self.input_func is not None:
            return self.input_func()
        assert session is not None
        return session.prompt("agent> ")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="A terminal AI agent with read_file, write_file, and run_bash tools.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print the version and exit",
    )
    parser.add_argument(
        "--prompt",
        metavar="TEXT",
        default=None,
        help="run one non-interactive turn and exit",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="auto-approve tool actions (dangerous)",
    )
    parser.add_argument(
        "--model",
        metavar="SLUG",
        default=None,
        help="override LLM_MODEL for this run",
    )
    parser.add_argument(
        "--base-url",
        metavar="URL",
        default=None,
        help="override LLM_BASE_URL for this run",
    )
    parser.add_argument(
        "--workspace",
        metavar="DIR",
        default=None,
        help="override AGENT_WORKSPACE for this run",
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
        # Injected clients (tests, embedding) still follow the selected model.
        llm.set_model(settings.model)

    cli = TerminalAgentCLI(
        settings,
        llm,
        input_func=input_func,
        auto_approve=args.yes or settings.auto_approve,
        interactive=args.prompt is None,
    )

    if args.prompt is not None:
        return cli.run_one_shot(args.prompt)
    return cli.run_repl()
