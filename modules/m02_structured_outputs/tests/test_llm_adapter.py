"""AnthropicStructuredLLM against a fake SDK client (no network)."""

from __future__ import annotations

from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types import Message
from anthropic.types.beta import BetaMessage

from m02_structured_outputs import AnthropicStructuredLLM, LLMCallError
from m02_structured_outputs.llm import SERVER_SIDE_FALLBACK_BETA, StructuredLLM

_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _message_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": '{"a":'},
            {"type": "text", "text": "1}"},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }
    base.update(overrides)
    return base


class _Endpoint:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _FakeClient:
    def __init__(self, result: Any) -> None:
        self.messages = _Endpoint(result)
        self.beta = type("Beta", (), {"messages": _Endpoint(result)})()


def _complete(llm: AnthropicStructuredLLM) -> Any:
    return llm.complete(
        system="sys",
        messages=[{"role": "user", "content": [{"type": "text", "text": "doc"}]}],
        output_schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        max_tokens=2048,
    )


def test_satisfies_protocol() -> None:
    assert isinstance(AnthropicStructuredLLM(client=_FakeClient(None)), StructuredLLM)


def test_request_shape_and_response_mapping_with_fallback() -> None:
    client = _FakeClient(BetaMessage.model_validate(_message_dict()))
    resp = _complete(AnthropicStructuredLLM(client=client, effort="high"))
    kwargs = client.beta.messages.kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["thinking"] == {"type": "adaptive"}
    assert kwargs["output_config"]["effort"] == "high"
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert kwargs["betas"] == [SERVER_SIDE_FALLBACK_BETA] and kwargs["fallbacks"] == "default"
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice"):
        assert forbidden not in kwargs
    assert resp.text == '{"a":1}'  # only text blocks, concatenated
    assert [b["type"] for b in resp.assistant_content] == ["thinking", "text", "text"]
    assert (resp.input_tokens, resp.output_tokens, resp.stop_reason) == (120, 30, "end_turn")


def test_plain_endpoint_and_refusal_category() -> None:
    msg = Message.model_validate(
        _message_dict(
            content=[],
            stop_reason="refusal",
            stop_details={"type": "refusal", "category": "cyber", "explanation": None},
        )
    )
    client = _FakeClient(msg)
    resp = _complete(AnthropicStructuredLLM(client=client, server_side_fallback=False))
    assert client.messages.kwargs and not client.beta.messages.kwargs
    assert resp.stop_reason == "refusal" and resp.refusal_category == "cyber" and resp.text == ""


@pytest.mark.parametrize(
    ("exc", "retryable", "status"),
    [
        (anthropic.BadRequestError("bad", response=httpx2.Response(400, request=_REQUEST), body=None), False, 400),
        (anthropic.AuthenticationError("auth", response=httpx2.Response(401, request=_REQUEST), body=None), False, 401),
        (anthropic.RateLimitError("slow", response=httpx2.Response(429, request=_REQUEST), body=None), True, 429),
        (anthropic.InternalServerError("oops", response=httpx2.Response(500, request=_REQUEST), body=None), True, 500),
        (anthropic.APIConnectionError(request=_REQUEST), True, None),
    ],
)
def test_error_mapping(exc: Exception, retryable: bool, status: int | None) -> None:
    llm = AnthropicStructuredLLM(client=_FakeClient(exc), server_side_fallback=False)
    with pytest.raises(LLMCallError) as info:
        _complete(llm)
    assert info.value.retryable is retryable
    assert info.value.status_code == status
