from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from terminal_agent.cli import main
from terminal_agent.llm import AssistantMessage, FakeLLM, LLMClient, LLMError


def _input_iterator(values: list[str]) -> Callable[[], str]:
    iterator = iter(values)

    def read() -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError from exc

    return read


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "sk-test-1234567890")
    monkeypatch.setenv("AGENT_ENV_FILE", str(tmp_path / "no-such.env"))


def test_cli_one_shot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM([AssistantMessage("fake reply")])

    code = main(["--prompt", "hi"], llm=llm)

    captured = capsys.readouterr()
    assert code == 0
    assert "fake reply" in captured.out


def test_cli_history_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM([AssistantMessage("one"), AssistantMessage("two")])

    code = main([], llm=llm, input_func=_input_iterator(["first", "second"]))

    assert code == 0
    assert len(llm.calls) == 2
    first_messages = llm.calls[0]["messages"]
    second_messages = llm.calls[1]["messages"]
    assert any(m.get("content") == "first" for m in first_messages)
    assert any(m.get("content") == "first" for m in second_messages)
    assert any(m.get("content") == "second" for m in second_messages)


def test_cli_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM([AssistantMessage("one"), AssistantMessage("two")])

    code = main(
        [],
        llm=llm,
        input_func=_input_iterator(["hello", "/reset", "again"]),
    )

    assert code == 0
    second_messages = llm.calls[1]["messages"]
    assert any(m.get("content") == "again" for m in second_messages)
    assert not any(m.get("content") == "hello" for m in second_messages)


class _FailingLLM(LLMClient):
    model = "fake/failing"

    def chat(self, messages, tools=None, **kwargs):  # type: ignore[no-untyped-def]
        raise LLMError("boom")


def test_cli_llm_error_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = _FailingLLM()

    code = main(["--prompt", "hi"], llm=llm)

    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert code == 1
    assert "boom" in combined
    assert "Traceback" not in combined


def test_cli_model_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _prepare(tmp_path, monkeypatch)
    llm = FakeLLM([AssistantMessage("ok")])

    code = main(["--prompt", "hi", "--model", "foo/bar"], llm=llm)

    assert code == 0
    assert llm.model == "foo/bar"
