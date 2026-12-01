from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import openai
import pytest

try:  # openai 3.x ships httpx2; older releases ship httpx.
    import httpx2 as httpx
except ImportError:  # pragma: no cover - compatibility with older openai
    import httpx  # type: ignore[no-redef]

from terminal_agent.config import Settings
from terminal_agent.llm import (
    AssistantMessage,
    FakeLLM,
    LLMError,
    OpenAICompatClient,
    ToolCall,
    Usage,
)


def _response(
    *,
    content: str | None = "hello",
    tool_calls: list[SimpleNamespace] | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=usage,
    )


def _http_response(status: int) -> httpx.Response:
    return httpx.Response(
        status,
        request=httpx.Request("POST", "https://example.test/v1/chat/completions"),
    )


def _status_error(status: int, message: str) -> openai.APIStatusError:
    return openai.APIStatusError(
        message, response=_http_response(status), body={"error": {"message": message}}
    )


def _client(settings: Settings, response: object) -> tuple[OpenAICompatClient, MagicMock]:
    sdk = MagicMock()
    sdk.chat.completions.create.return_value = response
    return OpenAICompatClient(settings, client=sdk, retry_base_delay=0), sdk


def test_fake_llm_pops_in_order() -> None:
    llm = FakeLLM([AssistantMessage("first"), AssistantMessage("second")])

    first = llm.chat([{"role": "user", "content": "one"}])
    second = llm.chat([{"role": "user", "content": "two"}], tools=[{"type": "function"}])

    assert first.content == "first"
    assert second.content == "second"
    assert len(llm.calls) == 2
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "one"}]
    assert llm.calls[1]["tools"] == [{"type": "function"}]


def test_openai_response_parsing(settings: Settings) -> None:
    response = _response(
        content="hi",
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                type="function",
                function=SimpleNamespace(
                    name="read_file", arguments='{"path": "notes.txt"}'
                ),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    client, _ = _client(settings, response)

    message = client.chat([{"role": "user", "content": "hi"}])

    assert message.content == "hi"
    assert len(message.tool_calls) == 1
    assert message.tool_calls[0].id == "call_1"
    assert message.tool_calls[0].name == "read_file"
    assert message.tool_calls[0].arguments_json == '{"path": "notes.txt"}'
    assert message.usage == Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3)


def test_retry_on_rate_limit(settings: Settings) -> None:
    response = _response()
    client, sdk = _client(settings, response)
    sdk.chat.completions.create.side_effect = [
        openai.RateLimitError(
            "rate limited", response=_http_response(429), body=None
        ),
        openai.RateLimitError(
            "rate limited", response=_http_response(429), body=None
        ),
        response,
    ]

    message = client.chat([{"role": "user", "content": "hi"}])

    assert message.content == "hello"
    assert sdk.chat.completions.create.call_count == 3


def test_no_retry_on_auth_error(settings: Settings) -> None:
    client, sdk = _client(settings, _response())
    sdk.chat.completions.create.side_effect = openai.AuthenticationError(
        "bad key", response=_http_response(401), body=None
    )

    with pytest.raises(LLMError, match="Authentication"):
        client.chat([{"role": "user", "content": "hi"}])

    assert sdk.chat.completions.create.call_count == 1


def test_openrouter_headers_and_extra_body(settings: Settings) -> None:
    response = _response()
    client, sdk = _client(settings, response)

    client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])

    assert client.default_headers["X-Title"] == "terminal-agent"
    assert "HTTP-Referer" in client.default_headers
    kwargs = sdk.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {"provider": {"require_parameters": True}}

    local_settings = Settings(
        api_key="sk-test",
        base_url="http://localhost:11434/v1",
        workspace=settings.workspace,
    )
    local_client, local_sdk = _client(local_settings, response)
    local_client.chat(
        [{"role": "user", "content": "hi"}], tools=[{"type": "function"}]
    )
    assert local_client.default_headers == {}
    assert "extra_body" not in local_sdk.chat.completions.create.call_args.kwargs


def test_error_body_with_200(settings: Settings) -> None:
    client, _ = _client(
        settings,
        SimpleNamespace(error={"message": "provider exploded"}, choices=[]),
    )

    with pytest.raises(LLMError, match="provider exploded"):
        client.chat([{"role": "user", "content": "hi"}])


def test_402_credits_message(settings: Settings) -> None:
    client, _ = _client(settings, _response())
    client._client.chat.completions.create.side_effect = _status_error(
        402, "payment required"
    )

    with pytest.raises(LLMError, match="credits"):
        client.chat([{"role": "user", "content": "hi"}])


def test_check_tool_support_caches(settings: Settings, workspace: Path) -> None:
    response = _response(content="OK")
    client, sdk = _client(settings, response)

    assert client.check_tool_support() is True
    assert client.check_tool_support() is True
    assert sdk.chat.completions.create.call_count == 1

    cache = workspace / ".agent" / "model_caps.json"
    assert cache.exists()
    assert "deepseek/deepseek-chat" in cache.read_text(encoding="utf-8")


def test_check_tool_support_false(settings: Settings, workspace: Path) -> None:
    client, sdk = _client(settings, _response())
    sdk.chat.completions.create.side_effect = _status_error(
        404, "No endpoints found that support tool use"
    )

    assert client.check_tool_support() is False
    assert client.check_tool_support() is False
    assert sdk.chat.completions.create.call_count == 1
