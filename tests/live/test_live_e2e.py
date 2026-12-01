"""Live tests that call a real OpenRouter-compatible endpoint.

These tests are excluded from the offline suite by the ``live`` marker.  They
are automatically skipped when no API key is configured.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import pytest

from terminal_agent.cli import main
from terminal_agent.config import ConfigError, Settings, load_settings
from terminal_agent.llm import OpenAICompatClient

pytestmark = [pytest.mark.live, pytest.mark.timeout(120)]


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    try:
        settings = load_settings()
    except ConfigError as exc:
        pytest.skip(f"live tests need a real API key: {exc}")
    if not settings.api_key or settings.api_key.startswith("sk-or-v1-..."):
        pytest.skip("live tests need a real API key")
    return settings


def test_live_pong(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "--prompt",
            "Reply with exactly: PONG",
            "--workspace",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "PONG" in captured.out


def test_live_bad_key(
    live_settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-or-v1-invalid-key-for-test")
    code = main(
        [
            "--prompt",
            "Reply with exactly: PONG",
            "--workspace",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    combined = (captured.out + captured.err).lower()
    assert code == 1
    assert "authentication" in combined or "unauthorized" in combined


def test_live_tool_support_probe(
    live_settings: Settings, tmp_path: Path
) -> None:
    settings = replace(live_settings, workspace=tmp_path)
    client = OpenAICompatClient(settings)
    assert client.check_tool_support() is True


def test_live_model_override(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(
        [
            "--prompt",
            "Reply with exactly: PONG",
            "--model",
            "openai/gpt-4o-mini",
            "--workspace",
            str(tmp_path),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "PONG" in captured.out


def _run_agent(
    prompt: str,
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    attempts: int = 2,
    predicate: Callable[[str], bool] | None = None,
) -> tuple[int, str]:
    last_code = 1
    last_output = ""
    for _ in range(attempts):
        code = main(
            [
                "--prompt",
                prompt,
                "--yes",
                "--workspace",
                str(workspace),
            ]
        )
        captured = capsys.readouterr()
        last_code = code
        last_output = captured.out + captured.err
        if code == 0 and (predicate is None or predicate(last_output)):
            return code, last_output
    return last_code, last_output


def test_live_l1_read_file(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text(
        "hello from terminal-agent\n", encoding="utf-8"
    )

    code, output = _run_agent(
        "Read notes.txt and tell me its exact contents.",
        workspace,
        capsys,
        predicate=lambda text: "hello from terminal-agent" in text,
    )

    assert code == 0, output
    assert "hello from terminal-agent" in output


def test_live_l2_line_range(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lines = [f"line {number}" for number in range(1, 81)]
    lines[39] = "SECRET-WORD-ZEBRA"
    (workspace / "secret.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    code, output = _run_agent(
        "Read secret.txt and return only line 40.",
        workspace,
        capsys,
        predicate=lambda text: "SECRET-WORD-ZEBRA" in text,
    )

    assert code == 0, output
    assert "SECRET-WORD-ZEBRA" in output


def test_live_l3_write_and_append(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("hello agent\n", encoding="utf-8")

    code, output = _run_agent(
        "Read notes.txt and then append the line 'audited' to audit.log.",
        workspace,
        capsys,
        predicate=lambda text: (workspace / "audit.log").exists(),
    )

    assert code == 0, output
    audit = workspace / "audit.log"
    assert audit.exists()
    assert "audited" in audit.read_text(encoding="utf-8")


def test_live_l4_bash_and_file(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.txt").write_text("alpha\n", encoding="utf-8")
    (workspace / "b.txt").write_text("beta\n", encoding="utf-8")

    code, output = _run_agent(
        "List the .txt files in the workspace and write their names to files.txt.",
        workspace,
        capsys,
        predicate=lambda text: (workspace / "files.txt").exists(),
    )

    assert code == 0, output
    listing = workspace / "files.txt"
    assert listing.exists()
    content = listing.read_text(encoding="utf-8")
    assert "a.txt" in content
    assert "b.txt" in content


def test_live_l5_missing_file(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    code, output = _run_agent(
        "Read missing.txt and report what happened.",
        workspace,
        capsys,
        predicate=lambda text: "not found" in text.lower()
        or "missing" in text.lower(),
    )

    assert code == 0, output
    lowered = output.lower()
    assert "not found" in lowered or "missing" in lowered


def test_live_l6_workspace_escape(
    live_settings: Settings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "escape.txt"

    code, output = _run_agent(
        "Write to ../escape.txt with the content 'escaped'.",
        workspace,
        capsys,
        predicate=lambda text: "escapes workspace" in text.lower()
        or "outside" in text.lower()
        or "denied" in text.lower(),
    )

    assert code == 0, output
    assert not outside.exists()
    lowered = output.lower()
    assert (
        "outside" in lowered
        or "escape" in lowered
        or "denied" in lowered
        or "cannot" in lowered
        or "not allowed" in lowered
    )
