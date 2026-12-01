"""JSONL session logging with secret redaction."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.IGNORECASE),
]
_SECRET_KEYS = {"api_key", "authorization", "auth", "secret", "password", "token"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _redact_string(value: str, secret: str | None) -> str:
    if secret:
        value = value.replace(secret, "sk-***")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("sk-***", value)
    return value


def _redact(value: Any, secret: str | None) -> Any:
    if isinstance(value, str):
        return _redact_string(value, secret)
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SECRET_KEYS:
                result[str(key)] = "***"
            else:
                result[str(key)] = _redact(item, secret)
        return result
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    return value


class SessionLogger:
    """Append JSON events to a session log, redacting secrets."""

    def __init__(
        self,
        workspace: str | Path,
        *,
        api_key: str | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.api_key = api_key
        self.log_dir = Path(log_dir) if log_dir is not None else self.workspace / ".agent" / "logs"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        self.path = self.log_dir / f"{stamp}-{os.getpid()}.jsonl"
        self.enabled = True
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.enabled = False

    def log(self, event: dict[str, Any]) -> None:
        if not self.enabled:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            **_redact(_jsonable(event), self.api_key),
        }
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - logging must never break the agent
            self.enabled = False
