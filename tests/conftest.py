from __future__ import annotations

from pathlib import Path

import pytest

from terminal_agent.config import Settings
from terminal_agent.tools import build_default_registry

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


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in CONFIG_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    # Disable .env discovery so tests never read the developer's real .env.
    monkeypatch.setenv("AGENT_ENV_FILE", str(tmp_path / "no-such.env"))


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def settings(workspace: Path) -> Settings:
    return Settings(
        api_key="sk-test-1234567890",
        base_url="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-chat",
        temperature=0.2,
        max_tokens=4096,
        timeout=30.0,
        openrouter_app_name="terminal-agent",
        openrouter_require_tools=True,
        max_steps=20,
        bash_timeout=60,
        workspace=workspace,
        auto_approve=False,
    )


@pytest.fixture
def registry(settings: Settings):
    return build_default_registry(settings)
