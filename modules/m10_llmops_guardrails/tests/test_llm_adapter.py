from __future__ import annotations

from types import SimpleNamespace

import pytest

from m10_llmops_guardrails.errors import LLMError
from m10_llmops_guardrails.llm import (
    AnthropicLLM,
    ChatMessage,
    LLMClient,
    LLMRequest,
    ToolCall,
    ToolSpec,
    cost_usd,
    estimate_tokens,
)


class FakeMessages:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def _raw(content, stop_reason="end_turn"):
    return SimpleNamespace(
        id="msg_123", model="claude-opus-5-5", stop_reason=stop_reason, content=content,
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
    )


def test_pricing_and_estimates() -> None:
    assert cost_usd(1_000_000, 0) == pytest.approx(4.0)
    assert cost_usd(0, 1_000_000) == pytest.approx(20.0)
    assert estimate_tokens("") == 0 and estimate_tokens("abcd" * 10) == 10


def test_request_wire_format() -> None:
    msgs = FakeMessages(_raw([SimpleNamespace(type="text", text="hi")]))
    llm = AnthropicLLM(SimpleNamespace(messages=msgs))
    assert isinstance(llm, LLMClient)
    request = LLMRequest(
        system="sys",
        messages=[
            ChatMessage(role="user", content="q"),
            ChatMessage(role="assistant", content="", tool_calls=[ToolCall(id="t1", name="a", arguments={"x": 1}), ToolCall(id="t2", name="b")]),
            ChatMessage(role="tool", content="r1", tool_call_id="t1"),
            ChatMessage(role="tool", content="r2", tool_call_id="t2", is_error=True),
        ],
        tools=[ToolSpec(name="a", description="d", input_schema={"type": "object"})],
        effort="low",
        response_schema={"type": "object"},
    )
    llm.complete(request)
    kw = msgs.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert not {"temperature", "top_p", "top_k"} & set(kw)
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True
    assert kw["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    wire = kw["messages"]
    assert [m["role"] for m in wire] == ["user", "assistant", "user"]
    assert [b["type"] for b in wire[1]["content"]] == ["tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in wire[2]["content"]] == ["t1", "t2"]  # merged into one user turn
    assert wire[2]["content"][1]["is_error"] is True


def test_response_parsing_branches_on_block_type() -> None:
    content = [
        SimpleNamespace(type="thinking", thinking="..."),
        SimpleNamespace(type="text", text="Looking up. "),
        SimpleNamespace(type="tool_use", id="toolu_1", name="get_order_status", input={"order_id": "A-10234"}),
    ]
    llm = AnthropicLLM(SimpleNamespace(messages=FakeMessages(_raw(content, "tool_use"))))
    resp = llm.complete(LLMRequest(system="s", messages=[ChatMessage(role="user", content="q")]))
    assert resp.text == "Looking up. "
    assert resp.tool_calls == [ToolCall(id="toolu_1", name="get_order_status", arguments={"order_id": "A-10234"})]
    assert (resp.stop_reason, resp.input_tokens, resp.output_tokens, resp.response_id) == ("tool_use", 120, 30, "msg_123")
    assert resp.cost_usd == pytest.approx(cost_usd(120, 30))


def test_api_errors_are_mapped() -> None:
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIStatusError("overloaded", response=httpx2.Response(529, request=request), body=None)
    llm = AnthropicLLM(SimpleNamespace(messages=FakeMessages(error=error)))
    with pytest.raises(LLMError) as info:
        llm.complete(LLMRequest(system="s", messages=[ChatMessage(role="user", content="q")]))
    assert info.value.status_code == 529 and info.value.retryable


def test_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError):
        AnthropicLLM()
