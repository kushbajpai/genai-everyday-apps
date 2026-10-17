"""SSE decoding, stream accumulation and the raw httpx client (fully offline)."""

from __future__ import annotations

import json
import random

import httpx
import pytest
from pydantic import ValidationError

from m01_token_mechanics.client import (
    API_VERSION,
    AnthropicHTTPClient,
    APIStatusError,
    ConfigurationError,
    MessagesRequest,
    RetryExhaustedError,
    RetryPolicy,
    SamplingParams,
    TransportError,
)
from m01_token_mechanics.messages import Message, TextBlock, ToolUseBlock
from m01_token_mechanics.replay import ScriptedClock, build_sse_stream, chunked, sse_event, streaming_transport
from m01_token_mechanics.sse import MessageAccumulator, SSEDecoder, StreamError, StreamProtocolError

REQ = MessagesRequest(max_tokens=64, messages=[Message(role="user", content="hi")])


def decode_all(data: bytes, size: int) -> list:
    dec = SSEDecoder()
    events = []
    for chunk in chunked(data, size):
        events.extend(dec.feed(chunk))
    events.extend(dec.flush())
    return events


# ---------------------------------------------------------------- SSE decoder
@pytest.mark.parametrize("size", [1, 2, 3, 7, 64, 10_000])
def test_decoder_is_chunk_boundary_agnostic(size: int) -> None:
    body = build_sse_stream(["Hé", "llo ", "🚀"])
    reference = decode_all(body, 10_000)
    assert decode_all(body, size) == reference
    assert [e.event for e in reference][:3] == ["message_start", "content_block_start", "ping"]


def test_decoder_handles_crlf_comments_and_multiline_data() -> None:
    raw = b": keep-alive\r\nevent: x\r\ndata: line1\r\ndata: line2\r\n\r\ndata: tail"
    events = decode_all(raw, 1)
    assert events[0].event == "x" and events[0].data == "line1\nline2"
    assert events[1].event == "message" and events[1].data == "tail"


def test_invalid_json_raises_protocol_error() -> None:
    acc = MessageAccumulator()
    (event,) = decode_all(b"event: message_start\ndata: {not json\n\n", 5)
    with pytest.raises(StreamProtocolError):
        acc.apply(event)


# ------------------------------------------------------------- accumulator
def test_accumulator_builds_text_and_tool_use() -> None:
    body = build_sse_stream(["The ", "answer"], input_tokens=12, output_tokens=30,
                            stop_reason="tool_use",
                            tool_use=("toolu_1", "lookup", ['{"order', '_id": 7', "}"]))
    acc = MessageAccumulator()
    streamed = [t for e in decode_all(body, 9) if (t := acc.apply(e))]
    msg = acc.result()
    assert "".join(streamed) == msg.text == "The answer"
    assert msg.stop_reason == "tool_use"
    assert msg.usage.input_tokens == 12 and msg.usage.output_tokens == 30
    tool = msg.content[1]
    assert isinstance(tool, ToolUseBlock) and tool.input == {"order_id": 7}


def test_accumulator_rejects_truncated_stream() -> None:
    body = build_sse_stream(["x"])
    cut = body[: body.index(b"event: message_stop")]
    acc = MessageAccumulator()
    for e in decode_all(cut, 50):
        acc.apply(e)
    with pytest.raises(StreamProtocolError):
        acc.result()


def test_accumulator_raises_on_error_event() -> None:
    acc = MessageAccumulator()
    body = sse_event("error", {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})
    with pytest.raises(StreamError) as info:
        for e in decode_all(body, 4):
            acc.apply(e)
    assert info.value.error_type == "overloaded_error"


def test_delta_before_message_start_is_protocol_error() -> None:
    acc = MessageAccumulator()
    body = sse_event("content_block_delta", {"type": "content_block_delta", "index": 0,
                                             "delta": {"type": "text_delta", "text": "x"}})
    with pytest.raises(StreamProtocolError):
        for e in decode_all(body, 100):
            acc.apply(e)


def test_unknown_events_and_blocks_are_tolerated() -> None:
    body = build_sse_stream(["ok"]).replace(
        b"event: ping", b'event: future_event\ndata: {"type":"future_event"}\n\nevent: ping')
    acc = MessageAccumulator()
    for e in decode_all(body, 13):
        acc.apply(e)
    assert acc.result().text == "ok"


# ------------------------------------------------------------------ request
def test_request_payload_shape() -> None:
    payload = REQ.to_payload(stream=True)
    assert payload == {"model": "claude-opus-5-5", "max_tokens": 64, "stream": True,
                       "messages": [{"role": "user", "content": "hi"}]}
    count_payload = REQ.to_payload(for_count=True)
    assert "max_tokens" not in count_payload and "stream" not in count_payload


def test_sampling_rejected_locally_for_opus_5_5() -> None:
    with pytest.raises(ValidationError):
        MessagesRequest(messages=REQ.messages, sampling=SamplingParams(temperature=0.2))
    legacy = MessagesRequest(model="legacy-model", messages=REQ.messages,
                             sampling=SamplingParams(temperature=0.2, top_p=0.9))
    body = legacy.to_payload()
    assert body["temperature"] == 0.2 and body["top_p"] == 0.9 and "sampling" not in body


def test_missing_key_is_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        AnthropicHTTPClient()


# ------------------------------------------------------------------- client
def make_client(handler, sleeps: list[float] | None = None, **kw) -> AnthropicHTTPClient:
    return AnthropicHTTPClient(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
        rng=random.Random(0),
        **kw,
    )


def ok_message(text: str = "hello") -> dict:
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                        {"type": "text", "text": text}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 2}}


def test_headers_and_create_message() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_message())

    with make_client(handler) as client:
        msg = client.create_message(REQ)
    assert msg.text == "hello"
    assert seen[0].url.path == "/v1/messages"
    assert seen[0].headers["x-api-key"] == "test-key"
    assert seen[0].headers["anthropic-version"] == API_VERSION
    assert json.loads(seen[0].content)["model"] == "claude-opus-5-5"


def test_retries_429_honouring_retry_after() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, headers={"retry-after": "2"},
                                  json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}})
        return httpx.Response(200, json=ok_message())

    sleeps: list[float] = []
    with make_client(handler, sleeps) as client:
        assert client.create_message(REQ).text == "hello"
    assert calls["n"] == 3 and sleeps == [2.0, 2.0]


def test_backoff_without_retry_after_is_bounded_full_jitter() -> None:
    policy = RetryPolicy(base_delay_s=0.5, max_delay_s=4.0)
    rng = random.Random(1)
    for attempt in range(8):
        assert 0.0 <= policy.delay(attempt, None, rng) <= min(4.0, 0.5 * 2**attempt)
    assert policy.delay(0, 100.0, rng) == 4.0  # retry-after is capped too


def test_non_retryable_400_raises_immediately() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, headers={"request-id": "req_1"},
                              json={"type": "error", "error": {"type": "invalid_request_error",
                                                               "message": "temperature not supported"}})

    with make_client(handler) as client, pytest.raises(APIStatusError) as info:
        client.create_message(REQ)
    assert calls["n"] == 1
    assert info.value.error_type == "invalid_request_error" and info.value.request_id == "req_1"


def test_retry_exhaustion_on_529() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}})

    sleeps: list[float] = []
    with make_client(handler, sleeps, retry=RetryPolicy(max_retries=2)) as client:
        with pytest.raises(RetryExhaustedError) as info:
            client.create_message(REQ)
    assert info.value.attempts == 3 and len(sleeps) == 2


def test_timeouts_are_retried_then_succeed() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectTimeout("connect timed out", request=request)
        return httpx.Response(200, json={"input_tokens": 42})

    with make_client(handler) as client:
        assert client.count_tokens(REQ) == 42
    assert calls["n"] == 2


def test_stream_message_timing_and_usage() -> None:
    body = build_sse_stream(["a", "b", "c", "d"], input_tokens=10, output_tokens=5)
    client = AnthropicHTTPClient(api_key="k", transport=streaming_transport(body, chunk_size=11),
                                 clock=ScriptedClock(steps=[0.5, 0.0, 0.0, 0.0, 0.1]))
    texts: list[str] = []
    with client:
        result = client.stream_message(REQ, on_text=texts.append)
    assert texts == ["a", "b", "c", "d"]
    assert result.message.usage.output_tokens == 5 and result.attempts == 1
    t = result.timing
    assert t.first_byte == pytest.approx(0.5)
    assert t.first_token == pytest.approx(0.5)
    assert t.end is not None and t.end > t.first_token


def test_stream_retries_on_503_before_first_event() -> None:
    body = build_sse_stream(["ok"])
    calls = {"n": 0}
    inner = streaming_transport(body)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"type": "error", "error": {"type": "api_error", "message": "x"}})
        return inner.handle_request(request)

    with make_client(handler) as client:
        result = client.stream_message(REQ)
    assert result.message.text == "ok" and result.attempts == 2


def test_stream_failure_after_first_event_is_not_retried() -> None:
    body = build_sse_stream(["partial"])
    calls = {"n": 0}

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield body[: body.index(b"event: content_block_stop")]  # text already delivered
            raise httpx.ReadError("connection reset")

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Broken())

    with make_client(handler) as client, pytest.raises(TransportError):
        client.stream_message(REQ)
    assert calls["n"] == 1


def test_response_text_skips_non_text_blocks() -> None:
    from m01_token_mechanics.messages import MessageResponse

    msg = MessageResponse.model_validate(ok_message("x") | {"content": [
        {"type": "thinking", "thinking": "hmm", "signature": ""},
        {"type": "brand_new_block", "payload": 1},
        {"type": "text", "text": "x"}]})
    assert msg.text == "x"
    assert isinstance(msg.content[2], TextBlock)
