"""LLM client abstractions.

The production client speaks the OpenAI-compatible chat-completions protocol.
OpenRouter is the default endpoint, but any compatible server works by changing
``LLM_BASE_URL``.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import openai
from openai import OpenAI

from .config import Settings


class LLMError(Exception):
    """A human-readable LLM failure that callers can show without a traceback."""


@dataclass
class ToolCall:
    """A tool call requested by the model."""

    id: str
    name: str
    arguments_json: str
    parsed_args: dict[str, Any] | None = None


@dataclass
class Usage:
    """Token usage reported by the provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass
class AssistantMessage:
    """A normalized assistant response."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None

    def to_message_dict(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments_json,
                    },
                }
                for call in self.tool_calls
            ]
        return message


class LLMClient(ABC):
    """Interface implemented by the real client and the scripted test client."""

    model: str = "unknown"

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AssistantMessage:
        """Send a conversation to the model and return one assistant message."""

    def check_tool_support(self) -> bool:
        """Return whether the configured model supports tool calling."""

        return True

    def set_model(self, model: str) -> None:
        """Change the model used by subsequent calls."""

        self.model = model


class OpenAICompatClient(LLMClient):
    """OpenAI-compatible chat client with retries and friendly errors."""

    RETRY_ATTEMPTS = 3
    RETRY_BASE_DELAY = 0.2

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        retry_base_delay: float | None = None,
    ) -> None:
        self.settings = settings
        self.model = settings.model
        self.default_headers = self._default_headers()
        self.retry_base_delay = (
            self.RETRY_BASE_DELAY if retry_base_delay is None else retry_base_delay
        )
        self._cache_path = Path(settings.workspace) / ".agent" / "model_caps.json"
        self._client = client or OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=settings.timeout,
            default_headers=self.default_headers or None,
            max_retries=0,
        )

    def _default_headers(self) -> dict[str, str]:
        if not self.settings.is_openrouter:
            return {}
        return {
            "X-Title": self.settings.openrouter_app_name,
            "HTTP-Referer": "https://github.com/local/terminal-agent",
        }

    def set_model(self, model: str) -> None:
        self.model = model
        self.settings = replace(self.settings, model=model)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        max_tokens: int | None = None,
    ) -> AssistantMessage:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": (
                self.settings.max_tokens if max_tokens is None else max_tokens
            ),
        }
        if tools:
            kwargs["tools"] = tools
        if (
            self.settings.is_openrouter
            and self.settings.openrouter_require_tools
            and tools
        ):
            kwargs["extra_body"] = {"provider": {"require_parameters": True}}

        response = self._create_with_retry(**kwargs)
        return self._parse_response(response)

    def _create_with_retry(self, **kwargs: Any) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, self.RETRY_ATTEMPTS + 1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.AuthenticationError as exc:
                raise self._translate_error(exc) from exc
            except openai.PermissionDeniedError as exc:
                raise self._translate_error(exc) from exc
            except openai.NotFoundError as exc:
                raise self._translate_error(exc) from exc
            except openai.RateLimitError as exc:
                last_error = exc
            except openai.APIConnectionError as exc:
                last_error = exc
            except openai.APIStatusError as exc:
                if exc.status_code >= 500:
                    last_error = exc
                else:
                    raise self._translate_error(exc) from exc
            except openai.APIError as exc:
                raise self._translate_error(exc) from exc

            if attempt < self.RETRY_ATTEMPTS:
                time.sleep(self.retry_base_delay * (2 ** (attempt - 1)))

        assert last_error is not None
        raise self._translate_error(last_error) from last_error

    def _translate_error(self, exc: Exception) -> LLMError:
        message = _error_message(exc)
        lower = message.lower()

        if isinstance(exc, openai.AuthenticationError):
            return LLMError(
                "Authentication failed. Check LLM_API_KEY (or OPENROUTER_API_KEY / "
                "OPENAI_API_KEY)."
            )
        if isinstance(exc, openai.PermissionDeniedError):
            return LLMError(f"Permission denied by the LLM provider: {message}")
        if isinstance(exc, openai.RateLimitError):
            return LLMError(
                "Rate limit exceeded. Wait a moment and try again, or use a cheaper model."
            )
        if isinstance(exc, openai.APIConnectionError):
            return LLMError(
                f"Could not reach the LLM provider at {self.settings.base_url}. "
                "Check your network connection and LLM_BASE_URL."
            )
        if isinstance(exc, openai.NotFoundError):
            if _looks_like_tool_unsupported(lower):
                return LLMError(
                    f"Model {self.model} does not support tool calling on OpenRouter. "
                    "Try deepseek/deepseek-chat."
                )
            return LLMError(
                f"Model or endpoint not found: {self.model}. Check LLM_MODEL and "
                f"LLM_BASE_URL. Details: {message}"
            )

        if isinstance(exc, openai.APIStatusError):
            status = exc.status_code
            if status == 402:
                return LLMError(
                    "OpenRouter credits exhausted. Add credits to your OpenRouter "
                    "account or switch to a free/cheaper model."
                )
            if status == 401:
                return LLMError(
                    "Authentication failed. Check LLM_API_KEY (or OPENROUTER_API_KEY / "
                    "OPENAI_API_KEY)."
                )
            if status == 404 and _looks_like_tool_unsupported(lower):
                return LLMError(
                    f"Model {self.model} does not support tool calling on OpenRouter. "
                    "Try deepseek/deepseek-chat."
                )
            if _looks_like_tool_unsupported(lower):
                return LLMError(
                    f"Model {self.model} does not support tool calling on OpenRouter. "
                    "Try deepseek/deepseek-chat."
                )
            if status >= 500:
                return LLMError(
                    f"LLM server error ({status}) from {self.settings.base_url}. "
                    "Try again shortly."
                )
            return LLMError(f"LLM API error ({status}): {message}")

        if isinstance(exc, openai.APIError):
            return LLMError(f"LLM API error: {message}")
        return LLMError(f"LLM request failed: {message}")

    def _parse_response(self, response: Any) -> AssistantMessage:
        error = _response_error(response)
        if error is not None:
            raise LLMError(f"LLM returned an error: {_format_error(error)}")

        choices = _get(response, "choices")
        if not choices:
            raise LLMError("LLM returned no choices (empty response).")

        choice = choices[0]
        message = _get(choice, "message")
        if message is None:
            raise LLMError("LLM returned a choice without a message.")

        content = _content_to_text(_get(message, "content"))
        raw_tool_calls = _get(message, "tool_calls") or []
        tool_calls: list[ToolCall] = []
        for index, raw_call in enumerate(raw_tool_calls):
            function = _get(raw_call, "function") or {}
            arguments = _get(function, "arguments")
            if arguments is None:
                arguments_json = "{}"
            elif isinstance(arguments, str):
                arguments_json = arguments
            else:
                arguments_json = json.dumps(arguments, ensure_ascii=False)
            tool_calls.append(
                ToolCall(
                    id=str(_get(raw_call, "id") or f"call_{index}"),
                    name=str(_get(function, "name") or ""),
                    arguments_json=arguments_json,
                )
            )

        usage = _parse_usage(_get(response, "usage"))
        return AssistantMessage(content=content, tool_calls=tool_calls, usage=usage)

    def _cache_key(self) -> str:
        return f"{self.settings.base_url}|{self.model}"

    def _read_cache(self) -> dict[str, Any]:
        try:
            if not self._cache_path.exists():
                return {}
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_cache(self, key: str, value: bool) -> None:
        try:
            cache = self._read_cache()
            cache[key] = value
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache_path.write_text(
                json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8"
            )
        except OSError:
            # A read-only workspace must not prevent chatting.
            pass

    def check_tool_support(self) -> bool:
        """Probe the model once and cache the result per model/endpoint."""

        key = self._cache_key()
        cache = self._read_cache()
        if key in cache:
            return bool(cache[key])

        probe_tools = [
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "description": "Do nothing. Used only for a capability probe.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        try:
            self.chat(
                [{"role": "user", "content": "Reply with OK."}],
                tools=probe_tools,
                max_tokens=16,
            )
        except LLMError as exc:
            if _looks_like_tool_unsupported(str(exc).lower()):
                self._write_cache(key, False)
                return False
            raise

        self._write_cache(key, True)
        return True


class FakeLLM(LLMClient):
    """Deterministic scripted client used by tests and scripted demos."""

    def __init__(
        self,
        responses: list[AssistantMessage | str],
        *,
        model: str = "fake/model",
        tool_support: bool = True,
    ) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.model = model
        self.tool_support = tool_support

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> AssistantMessage:
        self.calls.append(
            {
                "messages": _deepcopy(messages),
                "tools": _deepcopy(tools),
                "kwargs": dict(kwargs),
            }
        )
        if not self.responses:
            raise LLMError("FakeLLM ran out of scripted responses.")
        response = self.responses.pop(0)
        if isinstance(response, str):
            return AssistantMessage(content=response)
        return response

    def check_tool_support(self) -> bool:
        return self.tool_support

    def set_model(self, model: str) -> None:
        self.model = model


def _deepcopy(value: Any) -> Any:
    import copy

    return copy.deepcopy(value)


def _get(value: Any, key: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _response_error(response: Any) -> Any:
    if isinstance(response, dict):
        return response.get("error")
    error = getattr(response, "error", None)
    if error is not None:
        return error
    extra = getattr(response, "model_extra", None)
    if isinstance(extra, dict):
        return extra.get("error")
    return None


def _format_error(error: Any) -> str:
    if isinstance(error, dict):
        message = error.get("message")
        if message:
            return str(message)
        return json.dumps(error, ensure_ascii=False)
    return str(error)


def _error_message(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            message = error.get("message")
            if message:
                return str(message)
        return str(error)
    return str(exc)


def _content_to_text(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(part, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts) if parts else None
    return str(content)


def _parse_usage(raw: Any) -> Usage | None:
    if raw is None:
        return None
    prompt = int(_get(raw, "prompt_tokens", 0) or 0)
    completion = int(_get(raw, "completion_tokens", 0) or 0)
    total = int(_get(raw, "total_tokens", 0) or 0)
    if total == 0:
        total = prompt + completion
    return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


def _looks_like_tool_unsupported(lower: str) -> bool:
    return (
        "no endpoints found" in lower
        or "does not support tool" in lower
        or "doesn't support tool" in lower
        or "tool use" in lower
        or "tool calling" in lower
        or "function calling" in lower
        or "tools are not supported" in lower
        or "tool_choice" in lower
    )
