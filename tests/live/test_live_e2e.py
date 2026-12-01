"""Live tests that call a real OpenRouter-compatible endpoint.

These tests are excluded from the offline suite by the ``live`` marker.  They
are automatically skipped when no API key is configured.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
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
    monkeypatch.chdir(tmp_path)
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
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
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
