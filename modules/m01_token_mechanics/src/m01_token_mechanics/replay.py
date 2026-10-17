"""Offline replay helpers: synthesize byte-exact Messages-API SSE streams.

Used by the test-suite and by the lab's ``--offline`` mode so that the whole
HTTP/SSE/timing pipeline can be exercised deterministically without a key.
The streams follow the documented event order::

    message_start
    content_block_start (index 0, text)
    ping
    content_block_delta * N   (text_delta)
    content_block_stop
    [content_block_start/delta(input_json_delta)/stop for a tool_use block]
    message_delta  (stop_reason, cumulative usage.output_tokens)
    message_stop
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx

__all__ = ["ScriptedClock", "build_sse_stream", "chunked", "sse_event", "streaming_transport"]


def sse_event(event: str, data: dict[str, Any]) -> bytes:
    """Encode one SSE event exactly as the API does (``event:``, ``data:``, blank line)."""
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def build_sse_stream(
    text_chunks: Sequence[str],
    *,
    message_id: str = "msg_offline_01",
    model: str = "claude-opus-5-5",
    input_tokens: int = 25,
    output_tokens: int | None = None,
    stop_reason: str = "end_turn",
    tool_use: tuple[str, str, Sequence[str]] | None = None,
) -> bytes:
    """Build a complete stream. ``tool_use`` = (id, name, partial_json_chunks)."""
    out = [
        sse_event("message_start", {
            "type": "message_start",
            "message": {
                "id": message_id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 1},
            },
        }),
        sse_event("content_block_start", {
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""},
        }),
        sse_event("ping", {"type": "ping"}),
    ]
    for chunk in text_chunks:
        out.append(sse_event("content_block_delta", {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": chunk},
        }))
    out.append(sse_event("content_block_stop", {"type": "content_block_stop", "index": 0}))
    if tool_use is not None:
        tool_id, name, parts = tool_use
        out.append(sse_event("content_block_start", {
            "type": "content_block_start", "index": 1,
            "content_block": {"type": "tool_use", "id": tool_id, "name": name, "input": {}},
        }))
        for part in parts:
            out.append(sse_event("content_block_delta", {
                "type": "content_block_delta", "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": part},
            }))
        out.append(sse_event("content_block_stop", {"type": "content_block_stop", "index": 1}))
    final_out = output_tokens if output_tokens is not None else max(len(text_chunks), 1)
    out.append(sse_event("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": final_out},
    }))
    out.append(sse_event("message_stop", {"type": "message_stop"}))
    return b"".join(out)


def chunked(data: bytes, size: int) -> Iterator[bytes]:
    """Split bytes into fixed-size chunks -- deliberately ignoring line/UTF-8 boundaries."""
    for i in range(0, len(data), size):
        yield data[i : i + size]


class ScriptedClock:
    """Deterministic monotonic clock: each call advances by the next scripted step."""

    def __init__(self, start: float = 0.0, steps: Sequence[float] = (0.01,)) -> None:
        if not steps:
            raise ValueError("steps must not be empty")
        self._now = start
        self._steps = list(steps)
        self._i = 0

    def __call__(self) -> float:
        value = self._now
        step = self._steps[min(self._i, len(self._steps) - 1)]
        self._i += 1
        self._now += step
        return value


class _ChunkStream(httpx.SyncByteStream):
    def __init__(self, chunks: Sequence[bytes]) -> None:
        self._chunks = list(chunks)

    def __iter__(self) -> Iterator[bytes]:
        yield from self._chunks


def streaming_transport(
    body: bytes,
    chunk_size: int = 64,
    on_request: Callable[[httpx.Request], None] | None = None,
) -> httpx.MockTransport:
    """A MockTransport that answers every request with ``body`` as an SSE stream."""

    def handler(request: httpx.Request) -> httpx.Response:
        if on_request is not None:
            on_request(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "request-id": "req_offline"},
            stream=_ChunkStream(list(chunked(body, chunk_size))),
        )

    return httpx.MockTransport(handler)
