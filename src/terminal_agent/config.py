"""Configuration loading for terminal-agent.

Settings are read from, in descending order of precedence:

1. Explicit CLI overrides passed to :func:`load_settings`.
2. Real environment variables.
3. A ``.env`` file: the current directory first, then the terminal-agent
   checkout, then ``~/.config/smrt-agent/.env``. Set ``AGENT_ENV_FILE`` to
   force a specific file (or to disable discovery).
4. Defaults defined in this module.

The module deliberately reads dotenv values without mutating ``os.environ`` so
tests and long-running processes do not leak configuration between calls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

from dotenv import dotenv_values

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-chat"
DEFAULT_APP_NAME = "terminal-agent"
DEFAULT_AGENT_NAME = "smrt agent"
USER_CONFIG_DIR = Path.home() / ".config" / "smrt-agent"


class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated, immutable runtime configuration."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout: float = 120.0
    openrouter_app_name: str = DEFAULT_APP_NAME
    openrouter_require_tools: bool = True
    agent_name: str = DEFAULT_AGENT_NAME
    max_steps: int = 20
    bash_timeout: int = 60
    workspace: Path = Path(".")
    auto_approve: bool = False

    @property
    def is_openrouter(self) -> bool:
        """Whether this configuration points at OpenRouter."""

        return "openrouter.ai" in self.base_url.lower()

    @property
    def host(self) -> str:
        """A short host label for banners and logs."""

        parsed = urlparse(self.base_url)
        return parsed.netloc or self.base_url

    def _masked_key(self) -> str:
        key = self.api_key
        if len(key) <= 7:
            return "***"
        return f"{key[:3]}...{key[-4:]}"

    def __repr__(self) -> str:
        # Never expose the API key, even when a caller prints a Settings object.
        return (
            "Settings("
            f"api_key={self._masked_key()!r}, "
            f"base_url={self.base_url!r}, "
            f"model={self.model!r}, "
            f"temperature={self.temperature!r}, "
            f"max_tokens={self.max_tokens!r}, "
            f"timeout={self.timeout!r}, "
            f"openrouter_app_name={self.openrouter_app_name!r}, "
            f"openrouter_require_tools={self.openrouter_require_tools!r}, "
            f"agent_name={self.agent_name!r}, "
            f"max_steps={self.max_steps!r}, "
            f"bash_timeout={self.bash_timeout!r}, "
            f"workspace={self.workspace!r}, "
            f"auto_approve={self.auto_approve!r}"
            ")"
        )


def _default_env_file() -> Path | None:
    """Find a .env file to use when the caller did not pass one.

    Order:
    1. ``AGENT_ENV_FILE`` (exclusive when set, so tests can disable discovery)
    2. ``.env`` in the current directory (the project you are working on)
    3. ``.env`` next to the installed source (the terminal-agent checkout)
    4. ``~/.config/smrt-agent/.env`` (per-user config)
    """

    override = os.environ.get("AGENT_ENV_FILE")
    if override is not None and override.strip():
        return Path(override).expanduser()

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path.cwd() / ".env",
        repo_root / ".env",
        USER_CONFIG_DIR / ".env",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _env_file_values(env_file: Path | None) -> dict[str, str]:
    path = Path(env_file) if env_file is not None else _default_env_file()
    if path is None or not path.is_file():
        return {}
    values = dotenv_values(path)
    return {k: v for k, v in values.items() if v is not None}


def _first_nonempty(values: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        value = values.get(name)
        if value is not None and str(value).strip() != "":
            return str(value)
    return None


def _parse_int(name: str, raw: str | None, default: int) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_float(name: str, raw: str | None, default: float) -> float:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _parse_bool(name: str, raw: str | None, default: bool) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ConfigError(f"{name} must be a boolean (true/false), got {raw!r}")


def load_settings(
    env_file: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Settings:
    """Load and validate settings.

    ``overrides`` uses snake_case keys (``model``, ``base_url``, ``api_key``)
    and takes precedence over both the environment and the dotenv file.
    """

    dotenv = _env_file_values(env_file)
    merged: dict[str, str] = dict(dotenv)
    # Real environment variables always win over .env values.
    for key, value in os.environ.items():
        merged[key] = value

    overrides = dict(overrides or {})

    api_key = _first_nonempty(merged, "LLM_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY")
    override_key = _first_nonempty(overrides, "api_key", "LLM_API_KEY")
    if override_key:
        api_key = override_key
    if not api_key:
        raise ConfigError(
            "LLM_API_KEY not set. Copy .env.example to .env and add your OpenRouter key "
            "(or set OPENROUTER_API_KEY / OPENAI_API_KEY in the environment)."
        )

    base_url = _first_nonempty(merged, "LLM_BASE_URL") or DEFAULT_BASE_URL
    model = _first_nonempty(merged, "LLM_MODEL") or DEFAULT_MODEL
    app_name = _first_nonempty(merged, "OPENROUTER_APP_NAME") or DEFAULT_APP_NAME
    agent_name = _first_nonempty(merged, "AGENT_NAME") or DEFAULT_AGENT_NAME

    override_base_url = _first_nonempty(overrides, "base_url", "LLM_BASE_URL")
    override_model = _first_nonempty(overrides, "model", "LLM_MODEL")
    if override_base_url:
        base_url = override_base_url
    if override_model:
        model = override_model

    temperature = _parse_float(
        "LLM_TEMPERATURE", _first_nonempty(merged, "LLM_TEMPERATURE"), 0.2
    )
    max_tokens = _parse_int(
        "LLM_MAX_TOKENS", _first_nonempty(merged, "LLM_MAX_TOKENS"), 4096
    )
    timeout = _parse_float("LLM_TIMEOUT", _first_nonempty(merged, "LLM_TIMEOUT"), 120.0)
    require_tools = _parse_bool(
        "OPENROUTER_REQUIRE_TOOLS",
        _first_nonempty(merged, "OPENROUTER_REQUIRE_TOOLS"),
        True,
    )
    max_steps = _parse_int(
        "AGENT_MAX_STEPS", _first_nonempty(merged, "AGENT_MAX_STEPS"), 20
    )
    bash_timeout = _parse_int(
        "AGENT_BASH_TIMEOUT", _first_nonempty(merged, "AGENT_BASH_TIMEOUT"), 60
    )
    auto_approve = _parse_bool(
        "AGENT_AUTO_APPROVE", _first_nonempty(merged, "AGENT_AUTO_APPROVE"), False
    )

    workspace_raw = _first_nonempty(merged, "AGENT_WORKSPACE") or "."
    override_workspace = _first_nonempty(overrides, "workspace", "AGENT_WORKSPACE")
    if override_workspace:
        workspace_raw = override_workspace
    workspace = Path(workspace_raw).expanduser().resolve()

    if max_steps < 1:
        raise ConfigError("AGENT_MAX_STEPS must be at least 1")
    if bash_timeout < 1:
        raise ConfigError("AGENT_BASH_TIMEOUT must be at least 1")
    if max_tokens < 1:
        raise ConfigError("LLM_MAX_TOKENS must be at least 1")

    return Settings(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        openrouter_app_name=app_name,
        openrouter_require_tools=require_tools,
        agent_name=agent_name,
        max_steps=max_steps,
        bash_timeout=bash_timeout,
        workspace=workspace,
        auto_approve=auto_approve,
    )
