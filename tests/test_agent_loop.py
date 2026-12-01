from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from terminal_agent.agent import Agent, parse_tool_args
from terminal_agent.llm import AssistantMessage, FakeLLM, ToolCall
from terminal_agent.tools.base import Tool, ToolError, ToolRegistry


def _tool_call(call_id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments_json=arguments)


def test_final_answer_no_tools(settings, registry) -> None:
    llm = FakeLLM([AssistantMessage("hello")])
    agent = Agent(
        llm,
        registry,
        settings,
        messages=[{"role": "system", "content": "system"}],
    )

    result = agent.run_turn("hi")

    assert result == "hello"
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant"]
    assert llm.calls[0]["tools"] == registry.schemas()


def test_single_tool_then_answer(settings, registry, workspace: Path) -> None:
    (workspace / "notes.txt").write_text("hello\n", encoding="utf-8")
    llm = FakeLLM(
        [
            AssistantMessage(
                None, [_tool_call("call_1", "read_file", '{"path": "notes.txt"}')]
            ),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings)

    result = agent.run_turn("read the file")

    assert result == "done"
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert "hello" in tool_messages[0]["content"]
    assert "call_1" in [
        call["id"] for call in llm.calls[1]["messages"][1]["tool_calls"]
    ]


def test_parallel_tool_calls(settings, registry, workspace: Path) -> None:
    (workspace / "a.txt").write_text("A", encoding="utf-8")
    (workspace / "b.txt").write_text("B", encoding="utf-8")
    llm = FakeLLM(
        [
            AssistantMessage(
                None,
                [
                    _tool_call("a", "read_file", '{"path": "a.txt"}'),
                    _tool_call("b", "read_file", '{"path": "b.txt"}'),
                ],
            ),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings)

    result = agent.run_turn("read both")

    assert result == "done"
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["a", "b"]


def test_malformed_json_args(settings, registry) -> None:
    llm = FakeLLM(
        [
            AssistantMessage(
                None, [_tool_call("call_1", "read_file", "{not valid json")]
            ),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings)

    result = agent.run_turn("read")

    assert result == "done"
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert "invalid JSON" in tool_messages[0]["content"]


def test_fenced_and_empty_args() -> None:
    assert parse_tool_args('```json\n{"path": "x"}\n```') == {"path": "x"}
    assert parse_tool_args("") == {}
    assert parse_tool_args(None) == {}
    with pytest.raises(ToolError, match="invalid JSON"):
        parse_tool_args("{not json")


def test_unknown_tool(settings, registry) -> None:
    llm = FakeLLM(
        [
            AssistantMessage(None, [_tool_call("call_1", "nope", "{}")]),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings)

    result = agent.run_turn("do something")

    assert result == "done"
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert "Unknown tool" in tool_messages[0]["content"]


def test_max_steps(settings, registry, workspace: Path) -> None:
    (workspace / "notes.txt").write_text("hello\n", encoding="utf-8")
    limited = replace(settings, max_steps=3)
    llm = FakeLLM(
        [
            AssistantMessage(
                None, [_tool_call(f"call_{i}", "read_file", '{"path": "notes.txt"}')]
            )
            for i in range(3)
        ]
    )
    agent = Agent(llm, registry, limited)

    result = agent.run_turn("keep going")

    assert "Stopped" in result
    assert "3" in result
    assert len(llm.calls) == 3


def test_confirmation_denied(settings, registry, workspace: Path) -> None:
    llm = FakeLLM(
        [
            AssistantMessage(
                None,
                [
                    _tool_call(
                        "call_1",
                        "write_file",
                        '{"path": "x.txt", "content": "hi"}',
                    )
                ],
            ),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings, confirm=lambda _call: False)

    result = agent.run_turn("write")

    assert result == "done"
    assert not (workspace / "x.txt").exists()
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert "denied" in tool_messages[0]["content"].lower()


def test_schemas_sent_every_call(settings, registry, workspace: Path) -> None:
    (workspace / "notes.txt").write_text("hello\n", encoding="utf-8")
    llm = FakeLLM(
        [
            AssistantMessage(
                None, [_tool_call("call_1", "read_file", '{"path": "notes.txt"}')]
            ),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings)

    agent.run_turn("read")

    assert len(llm.calls) == 2
    assert llm.calls[0]["tools"] == registry.schemas()
    assert llm.calls[1]["tools"] == registry.schemas()


def test_events_emitted(settings, registry, workspace: Path) -> None:
    (workspace / "notes.txt").write_text("hello\n", encoding="utf-8")
    events: list[dict] = []
    llm = FakeLLM(
        [
            AssistantMessage(
                None, [_tool_call("call_1", "read_file", '{"path": "notes.txt"}')]
            ),
            AssistantMessage("done"),
        ]
    )
    agent = Agent(llm, registry, settings, on_event=events.append)

    agent.run_turn("read")

    types = [event["type"] for event in events]
    tool_events = [
        event for event in events if event["type"] in {"tool_call", "tool_result"}
    ]
    assert [event["type"] for event in tool_events] == ["tool_call", "tool_result"]
    assert tool_events[0]["call"].name == "read_file"
    assert tool_events[1]["result"].ok is True
    assert types.count("llm_start") == 2
    assert types.count("llm_end") == 2


def test_cancel_keeps_history_valid(settings, workspace: Path) -> None:
    registry = ToolRegistry()

    def explode(**_: object) -> str:
        raise KeyboardInterrupt

    registry.register(
        Tool(
            name="explode",
            description="Always cancelled",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=explode,
        )
    )
    llm = FakeLLM(
        [
            AssistantMessage(
                None,
                [
                    _tool_call("call_1", "explode", "{}"),
                    _tool_call("call_2", "read_file", '{"path": "notes.txt"}'),
                ],
            )
        ]
    )
    agent = Agent(llm, registry, settings)

    result = agent.run_turn("go")

    assert result == "Cancelled by user."
    assistant = next(
        m for m in agent.messages if m["role"] == "assistant" and m.get("tool_calls")
    )
    ids = [call["id"] for call in assistant["tool_calls"]]
    tool_ids = [m["tool_call_id"] for m in agent.messages if m["role"] == "tool"]
    assert set(ids) <= set(tool_ids)
    assert len(llm.calls) == 1
