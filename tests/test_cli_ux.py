from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pytest

from terminal_agent.agent import Agent
from terminal_agent.cli import TerminalAgentCLI, main
from terminal_agent.llm import AssistantMessage, FakeLLM, ToolCall, Usage
from terminal_agent.logging import SessionLogger


def _input_iterator(values: list[str]) -> Callable[[], str]:
    iterator = iter(values)

    def _next() -> str:
        return next(iterator)

    return _next


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test-1234567890")
    monkeypatch.setenv("AGENT_ENV_FILE", str(tmp_path / "no-such.env"))


def test_slash_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM([])
    commands = [
        "/help",
        "/tools",
        "/model x/y",
        "/model",
        "/history",
        "/reset",
        "/usage",
        "/exit",
    ]

    code = main([], llm=llm, input_func=_input_iterator(commands))

    captured = capsys.readouterr()
    assert code == 0
    assert "Commands" in captured.out
    assert "read_file" in captured.out
    assert "write_file" in captured.out
    assert "run_bash" in captured.out
    assert "x/y" in captured.out
    assert "History cleared" in captured.out
    assert "Last turn" in captured.out
    assert llm.model == "x/y"
    assert llm.calls == []


def test_confirm_always(
    settings,
    registry,
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    llm = FakeLLM(
        [
            AssistantMessage(
                None,
                [ToolCall("1", "run_bash", '{"command": "echo hi"}')],
            ),
            AssistantMessage(
                None,
                [ToolCall("2", "run_bash", '{"command": "echo bye"}')],
            ),
            AssistantMessage("done"),
        ]
    )
    prompts = 0

    def confirm_input() -> str:
        nonlocal prompts
        prompts += 1
        if prompts > 1:
            raise AssertionError("confirmation should have been remembered")
        return "a"

    cli = TerminalAgentCLI(
        settings,
        llm,
        registry=registry,
        input_func=confirm_input,
        interactive=True,
    )

    answer = cli.run_turn("run both commands")

    assert answer == "done"
    assert prompts == 1
    tool_outputs = [
        message.get("content") or ""
        for message in cli.messages
        if message.get("role") == "tool"
    ]
    assert any("hi" in output for output in tool_outputs)
    assert any("bye" in output for output in tool_outputs)


def test_prompt_mode_denies_without_yes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "builtins.input",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("one-shot mode must not read stdin")
        ),
    )
    llm = FakeLLM(
        [
            AssistantMessage(
                None,
                [ToolCall("1", "write_file", '{"path": "x.txt", "content": "hi"}')],
            ),
            AssistantMessage("denied"),
        ]
    )

    code = main(["--prompt", "write x.txt"], llm=llm)

    assert code == 0
    assert not (tmp_path / "x.txt").exists()
    tool_messages = [
        message for message in llm.calls[1]["messages"] if message.get("role") == "tool"
    ]
    assert "denied" in tool_messages[0]["content"].lower()


def test_yes_auto_approves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM(
        [
            AssistantMessage(
                None,
                [ToolCall("1", "write_file", '{"path": "x.txt", "content": "hi"}')],
            ),
            AssistantMessage("written"),
        ]
    )

    code = main(["--prompt", "write x.txt", "--yes"], llm=llm)

    assert code == 0
    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "hi"


def test_log_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM([AssistantMessage("hello")])

    code = main(["--prompt", "hi"], llm=llm)

    assert code == 0
    logs = list((tmp_path / ".agent" / "logs").glob("*.jsonl"))
    assert logs
    lines = logs[0].read_text(encoding="utf-8").splitlines()
    assert lines
    events = [json.loads(line) for line in lines]
    kinds = {event.get("type") for event in events}
    assert "turn_start" in kinds
    assert "turn_end" in kinds
    assert "message" in kinds


def test_log_redacts_key(workspace: Path) -> None:
    key = "sk-or-v1-abcdefghijklmnop"
    logger = SessionLogger(workspace, api_key=key)
    logger.log(
        {
            "type": "message",
            "content": f"my key is {key}",
            "api_key": key,
        }
    )

    text = logger.path.read_text(encoding="utf-8")
    assert key not in text
    assert "sk-***" in text
    assert json.loads(text.strip())["api_key"] == "***"


def test_usage_accumulates(settings, registry) -> None:
    llm = FakeLLM(
        [
            AssistantMessage("one", usage=Usage(10, 5, 15)),
            AssistantMessage("two", usage=Usage(20, 7, 27)),
        ]
    )
    agent = Agent(llm, registry, settings)

    agent.run_turn("first")
    agent.run_turn("second")

    assert agent.total_usage == Usage(30, 12, 42)
    assert agent.turn_usage == Usage(20, 7, 27)


def test_workspace_command_rebinds_tools(settings, registry, tmp_path: Path) -> None:
    llm = FakeLLM([])
    cli = TerminalAgentCLI(settings, llm, registry=registry, interactive=False)
    target = tmp_path / "other-project"
    target.mkdir()

    cli._handle_command(f"/workspace {target}")

    assert cli.settings.workspace == target.resolve()
    result = cli.registry.execute(
        "write_file", {"path": "hello.txt", "content": "hi"}
    )
    assert result.ok is True
    assert (target / "hello.txt").read_text(encoding="utf-8") == "hi"


def test_workspace_command_cd_alias(settings, registry, tmp_path: Path) -> None:
    llm = FakeLLM([])
    cli = TerminalAgentCLI(settings, llm, registry=registry, interactive=False)
    target = tmp_path / "alias-project"
    target.mkdir()

    cli._handle_command(f"/cd {target}")

    assert cli.settings.workspace == target.resolve()
