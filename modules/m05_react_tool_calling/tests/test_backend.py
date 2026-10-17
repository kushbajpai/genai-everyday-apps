"""AnthropicBackend request/response translation and error mapping (no network)."""

from __future__ import annotations

import io
import json
import logging
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest

from m05_react_tool_calling import (
    AnthropicBackend,
    LLMBackend,
    Message,
    ModelRequest,
    RateLimitedError,
    ScriptedBackend,
    ThinkingBlock,
    ToolResultBlock,
    TransientBackendError,
    configure_logging,
    log_event,
    tool_call,
)
from m05_react_tool_calling.errors import FatalBackendError


class FakeMessages:
    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def fake_client(**kwargs: Any) -> tuple[SimpleNamespace, FakeMessages]:
    messages = FakeMessages(**kwargs)
    return SimpleNamespace(messages=messages), messages


def sdk_response(stop_reason: str = "tool_use") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        model="claude-opus-5-5",
        usage=SimpleNamespace(input_tokens=1200, output_tokens=85),
        content=[
            SimpleNamespace(type="thinking", thinking="Need the price.", signature="sig-abc"),
            SimpleNamespace(type="text", text="Looking it up."),
            SimpleNamespace(type="tool_use", id="toolu_01", name="get_product", input={"sku": "SKU-1001"}),
            SimpleNamespace(type="server_tool_use", id="srv"),  # unknown block types are skipped
        ],
    )


def request_with_history() -> ModelRequest:
    call = tool_call("get_product", {"sku": "SKU-1001"}, id="toolu_00")
    return ModelRequest(
        system="sys",
        messages=[
            Message.user_text("price?"),
            Message(role="assistant", content=[ThinkingBlock(thinking="", signature="s0"), call]),
            Message(
                role="user",
                content=[ToolResultBlock(tool_use_id="toolu_00", content="boom", is_error=True)],
            ),
        ],
        tools=[{"name": "get_product", "description": "d", "input_schema": {"type": "object"}, "strict": True}],
    )


def http_error(cls: type[anthropic.APIStatusError], status: int, headers: dict[str, str] | None = None) -> Exception:
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status, headers=headers or {}, request=req, json={"error": {"type": "x"}})
    return cls("error", response=resp, body=None)


def test_protocol_conformance() -> None:
    client, _ = fake_client(response=sdk_response())
    assert isinstance(AnthropicBackend(client=client), LLMBackend)
    assert isinstance(ScriptedBackend([]), LLMBackend)


def test_request_shape_follows_model_rules() -> None:
    client, messages = fake_client(response=sdk_response())
    AnthropicBackend(client=client, effort="high").complete(request_with_history())
    params = messages.calls[0]
    assert params["model"] == "claude-opus-5-5"
    assert params["tool_choice"] == {"type": "auto"}  # forced any/tool is a 400 on this model
    assert params["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert params["output_config"] == {"effort": "high"}
    for banned in ("temperature", "top_p", "top_k"):
        assert banned not in params
    assert params["tools"][0]["strict"] is True
    wire = params["messages"]
    assert wire[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "s0"}  # replayed verbatim
    assert wire[2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "toolu_00",
        "content": "boom",
        "is_error": True,
    }
    assert params["extra_body"] == {"fallbacks": "default"}


def test_no_tools_means_no_tool_choice_and_fallback_optional() -> None:
    client, messages = fake_client(response=sdk_response("end_turn"))
    backend = AnthropicBackend(client=client, refusal_fallback=False)
    backend.complete(ModelRequest(system="s", messages=[Message.user_text("hi")], tools=[]))
    assert "tool_choice" not in messages.calls[0] and "extra_body" not in messages.calls[0]


def test_successful_tool_result_omits_is_error() -> None:
    msg = Message(role="user", content=[ToolResultBlock(tool_use_id="a", content="ok")])
    assert msg.to_api()["content"][0] == {"type": "tool_result", "tool_use_id": "a", "content": "ok"}


def test_response_parsing() -> None:
    client, _ = fake_client(response=sdk_response())
    result = AnthropicBackend(client=client).complete(request_with_history())
    assert result.stop_reason == "tool_use"
    assert [b.type for b in result.content] == ["thinking", "text", "tool_use"]
    assert result.tool_uses[0].input == {"sku": "SKU-1001"}
    assert result.thoughts == ["Need the price.", "Looking it up."]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (1200, 85)


def test_unexpected_stop_reason_is_fatal() -> None:
    client, _ = fake_client(response=sdk_response("something_new"))
    with pytest.raises(FatalBackendError, match="unexpected stop_reason"):
        AnthropicBackend(client=client).complete(request_with_history())


@pytest.mark.parametrize(
    "error, expected, retry_after",
    [
        (http_error(anthropic.RateLimitError, 429, {"retry-after": "7"}), RateLimitedError, 7.0),
        (http_error(anthropic.RateLimitError, 429), RateLimitedError, None),
        (http_error(anthropic.InternalServerError, 500), TransientBackendError, None),
        (http_error(anthropic.APIStatusError, 529), TransientBackendError, None),
        (http_error(anthropic.BadRequestError, 400), FatalBackendError, None),
        (http_error(anthropic.AuthenticationError, 401), FatalBackendError, None),
        (
            anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com")),
            TransientBackendError,
            None,
        ),
    ],
)
def test_error_mapping(error: Exception, expected: type[Exception], retry_after: float | None) -> None:
    client, _ = fake_client(error=error)
    with pytest.raises(expected) as info:
        AnthropicBackend(client=client).complete(request_with_history())
    if isinstance(info.value, RateLimitedError):
        assert info.value.retry_after_s == retry_after


def test_missing_api_key_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(FatalBackendError, match="ANTHROPIC_API_KEY"):
        AnthropicBackend()


def test_json_lines_formatter() -> None:
    stream = io.StringIO()
    logger = configure_logging(logging.DEBUG, stream=stream)
    log_event(logging.getLogger("m05.test"), "unit_event", step=3, payload={"a": object()})
    configure_logging(logging.DEBUG, stream=stream)  # idempotent: no duplicate handlers
    log_event(logging.getLogger("m05.test"), "second")
    lines = stream.getvalue().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record["event"] == "unit_event" and record["step"] == 3 and record["level"] == "info"
    assert record["logger"] == "m05.test"
    assert record["payload"]["a"].startswith("<object object")  # non-JSON values never crash logging
    assert len([h for h in logger.handlers if getattr(h, "_m05_json", False)]) == 1
    configure_logging(logging.WARNING)
