from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from terminal_agent import __version__
from terminal_agent.config import ConfigError, load_settings

ROOT = Path(__file__).resolve().parents[1]

CONFIG_ENV_KEYS = [
    "LLM_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT",
    "OPENROUTER_APP_NAME",
    "OPENROUTER_REQUIRE_TOOLS",
    "AGENT_NAME",
    "AGENT_ENV_FILE",
    "AGENT_MAX_STEPS",
    "AGENT_BASH_TIMEOUT",
    "AGENT_WORKSPACE",
    "AGENT_AUTO_APPROVE",
]


def clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def write_env(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(
        tmp_path,
        "\n".join(
            [
                "LLM_API_KEY=sk-test-1234",
                "LLM_MODEL=foo/bar",
                "LLM_BASE_URL=http://localhost:11434/v1",
                "AGENT_WORKSPACE=relative-workspace",
            ]
        ),
    )

    settings = load_settings(env_file=env_file)

    assert settings.api_key == "sk-test-1234"
    assert settings.model == "foo/bar"
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.workspace == (Path.cwd() / "relative-workspace").resolve()


def test_env_var_overrides_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(
        tmp_path,
        "LLM_API_KEY=sk-test-1234\nLLM_MODEL=from-file\n",
    )
    monkeypatch.setenv("LLM_MODEL", "from-env")

    settings = load_settings(env_file=env_file)

    assert settings.model == "from-env"


def test_missing_key_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(tmp_path, "LLM_MODEL=foo/bar\n")

    with pytest.raises(ConfigError, match="LLM_API_KEY not set"):
        load_settings(env_file=env_file)


def test_bad_int_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(
        tmp_path,
        "LLM_API_KEY=sk-test-1234\nAGENT_MAX_STEPS=abc\n",
    )

    with pytest.raises(ConfigError, match="AGENT_MAX_STEPS"):
        load_settings(env_file=env_file)


def test_repr_masks_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    secret = "sk-or-v1-abcdefghijklmnop"
    env_file = write_env(tmp_path, f"LLM_API_KEY={secret}\n")

    settings = load_settings(env_file=env_file)
    rendered = repr(settings)

    assert secret not in rendered
    assert "sk-...mnop" in rendered


def test_workspace_resolved_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(
        tmp_path,
        "LLM_API_KEY=sk-test-1234\nAGENT_WORKSPACE=relative/workspace\n",
    )

    settings = load_settings(env_file=env_file)

    assert settings.workspace.is_absolute()
    assert settings.workspace == (Path.cwd() / "relative/workspace").resolve()


def test_cli_smoke_version() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "terminal_agent", "--version"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert result.returncode == 0
    assert "terminal-agent" in result.stdout
    assert __version__ in result.stdout


def test_defaults_openrouter_deepseek(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(tmp_path, "LLM_API_KEY=sk-test-1234\n")

    settings = load_settings(env_file=env_file)

    assert settings.base_url == "https://openrouter.ai/api/v1"
    assert settings.model == "deepseek/deepseek-chat"


def test_key_fallback_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(tmp_path, "LLM_MODEL=foo/bar\n")

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fallback")
    settings = load_settings(env_file=env_file)
    assert settings.api_key == "sk-or-fallback"

    monkeypatch.setenv("LLM_API_KEY", "sk-primary")
    settings = load_settings(env_file=env_file)
    assert settings.api_key == "sk-primary"


def test_cli_override_beats_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(
        tmp_path,
        "LLM_API_KEY=sk-test-1234\nLLM_MODEL=env/model\nLLM_BASE_URL=http://env.example/v1\n",
    )

    settings = load_settings(
        env_file=env_file,
        overrides={"model": "override/model", "base_url": "http://override.example/v1"},
    )

    assert settings.model == "override/model"
    assert settings.base_url == "http://override.example/v1"


def test_is_openrouter_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(
        tmp_path,
        "LLM_API_KEY=sk-test-1234\nLLM_BASE_URL=https://openrouter.ai/api/v1\n",
    )
    assert load_settings(env_file=env_file).is_openrouter is True

    env_file.write_text(
        "LLM_API_KEY=sk-test-1234\nLLM_BASE_URL=http://localhost:11434/v1\n",
        encoding="utf-8",
    )
    assert load_settings(env_file=env_file).is_openrouter is False


def test_agent_name_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(tmp_path, "LLM_API_KEY=sk-test-1234\n")

    assert load_settings(env_file=env_file).agent_name == "smrt agent"


def test_agent_name_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    env_file = write_env(tmp_path, "LLM_API_KEY=sk-test-1234\nAGENT_NAME=my agent\n")

    assert load_settings(env_file=env_file).agent_name == "my agent"


def test_env_file_override_via_agent_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_config_env(monkeypatch)
    env_file = tmp_path / "custom.env"
    env_file.write_text("LLM_API_KEY=sk-from-custom\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("AGENT_ENV_FILE", str(env_file))

    assert load_settings().api_key == "sk-from-custom"


def test_env_file_discovery_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_config_env(monkeypatch)
    elsewhere = tmp_path / "empty"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("AGENT_ENV_FILE", str(tmp_path / "no-such.env"))

    with pytest.raises(ConfigError, match="LLM_API_KEY not set"):
        load_settings()


def test_cwd_env_preferred(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_config_env(monkeypatch)
    monkeypatch.delenv("AGENT_ENV_FILE", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text("LLM_API_KEY=sk-from-cwd\n", encoding="utf-8")
    monkeypatch.chdir(project)

    assert load_settings().api_key == "sk-from-cwd"
