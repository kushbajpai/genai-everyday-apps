"""Incremental Server-Sent Events decoding and Messages-API stream accumulation.

Two layers, deliberately separate:

1. :class:`SSEDecoder` knows only the SSE wire format (``event:``/``data:``
   lines terminated by a blank line). It is fed arbitrary byte chunks, because
   TCP gives no guarantee that a network read ends on a line -- or even on a
   UTF-8 character -- boundary.
2. :class:`MessageAccumulator` knows the Anthropic event grammar
   (``message_start`` -> ``content_block_*`` -> ``message_delta`` ->
   ``message_stop``) and folds events into a final :class:`MessageResponse`.
"""

from __future__ import annotations

import codecs
import json
import logging
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, Field

from .messages import MessageResponse, Usage

__all__ = [
    "MessageAccumulator",
    "SSEDecoder",
    "ServerSentEvent",
    "StreamError",
    "StreamProtocolError",
]

logger = logging.getLogger(__name__)


class ServerSentEvent(BaseModel):
    event: str = "message"
    data: str = ""
    id: str | None = None
    retry: int | None = None

    def json_data(self) -> dict[str, Any]:
        try:
            value = json.loads(self.data)
        except json.JSONDecodeError as exc:
            raise StreamProtocolError(f"event {self.event!r} carried invalid JSON") from exc
        if not isinstance(value, dict):
            raise StreamProtocolError(f"event {self.event!r} data is not a JSON object")
        return value


class StreamProtocolError(RuntimeError):
    """The byte stream violated the SSE format or the Messages event grammar."""


class StreamError(RuntimeError):
    """The server sent an ``error`` event mid-stream (e.g. ``overloaded_error``)."""

    def __init__(self, error_type: str, message: str) -> None:
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type
        self.message = message


class SSEDecoder:
    """Incremental SSE parser per the WHATWG HTML spec, section 9.2.6."""

    def __init__(self) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buffer = ""
        self._event = ""
        self._data: list[str] = []
        self._id: str | None = None
        self._retry: int | None = None

    def feed(self, chunk: bytes) -> Iterator[ServerSentEvent]:
        """Consume a chunk; yield every event completed by it."""
        self._buffer += self._utf8.decode(chunk)
        while True:
            line, sep, rest = self._split_line(self._buffer)
            if not sep:
                return
            self._buffer = rest
            event = self._process_line(line)
            if event is not None:
                yield event

    def flush(self) -> Iterator[ServerSentEvent]:
        """Call at end of stream: dispatch a final event lacking its blank line."""
        self._buffer += self._utf8.decode(b"", final=True)
        if self._buffer:
            event = self._process_line(self._buffer)
            self._buffer = ""
            if event is not None:
                yield event
        event = self._process_line("")
        if event is not None:
            yield event

    @staticmethod
    def _split_line(buffer: str) -> tuple[str, str, str]:
        # Lines may end in \r\n, \n or \r. A trailing lone \r could be the first
        # half of \r\n split across chunks, so wait for more data in that case.
        for i, ch in enumerate(buffer):
            if ch == "\n":
                return buffer[:i], "\n", buffer[i + 1 :]
            if ch == "\r":
                if i + 1 == len(buffer):
                    return buffer, "", ""
                if buffer[i + 1] == "\n":
                    return buffer[:i], "\r\n", buffer[i + 2 :]
                return buffer[:i], "\r", buffer[i + 1 :]
        return buffer, "", ""

    def _process_line(self, line: str) -> ServerSentEvent | None:
        if line == "":
            if not self._data and not self._event:
                return None
            event = ServerSentEvent(
                event=self._event or "message",
                data="\n".join(self._data),
                id=self._id,
                retry=self._retry,
            )
            self._event, self._data = "", []
            return event
        if line.startswith(":"):
            return None  # comment / keep-alive
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            self._event = value
        elif field == "data":
            self._data.append(value)
        elif field == "id":
            self._id = value
        elif field == "retry" and value.isdigit():
            self._retry = int(value)
        return None


class _BlockState(BaseModel):
    block: dict[str, Any]
    partial_json: list[str] = Field(default_factory=list)


class MessageAccumulator:
    """Fold Messages-API stream events into a final :class:`MessageResponse`."""

    def __init__(self) -> None:
        self._message: dict[str, Any] | None = None
        self._blocks: dict[int, _BlockState] = {}
        self._usage = Usage()
        self.stop_reason: str | None = None
        self.stop_sequence: str | None = None
        self.done = False

    def apply(self, event: ServerSentEvent) -> str | None:
        """Apply one event. Returns newly streamed *visible* text, if any."""
        name = event.event
        if name == "ping":
            return None
        payload = event.json_data()
        kind = payload.get("type", name)
        if kind == "error" or name == "error":
            err = payload.get("error", {})
            raise StreamError(str(err.get("type", "unknown_error")), str(err.get("message", "")))
        if kind == "message_start":
            self._message = dict(payload["message"])
            self._usage = Usage.model_validate(self._message.get("usage") or {})
            return None
        if self._message is None:
            raise StreamProtocolError(f"{kind!r} received before message_start")
        if kind == "content_block_start":
            self._blocks[int(payload["index"])] = _BlockState(block=dict(payload["content_block"]))
            return None
        if kind == "content_block_delta":
            return self._apply_delta(int(payload["index"]), payload["delta"])
        if kind == "content_block_stop":
            self._finish_block(int(payload["index"]))
            return None
        if kind == "message_delta":
            delta = payload.get("delta", {})
            self.stop_reason = delta.get("stop_reason", self.stop_reason)
            self.stop_sequence = delta.get("stop_sequence", self.stop_sequence)
            # usage in message_delta is cumulative, so overwrite rather than add.
            merged = self._usage.model_dump() | (payload.get("usage") or {})
            self._usage = Usage.model_validate(merged)
            return None
        if kind == "message_stop":
            self.done = True
            return None
        logger.debug("ignoring unknown stream event type %r", kind)
        return None

    def _apply_delta(self, index: int, delta: dict[str, Any]) -> str | None:
        state = self._blocks.get(index)
        if state is None:
            raise StreamProtocolError(f"delta for unknown content block {index}")
        dtype = delta.get("type")
        block = state.block
        if dtype == "text_delta":
            block["text"] = block.get("text", "") + delta["text"]
            return str(delta["text"])
        if dtype == "input_json_delta":
            state.partial_json.append(delta.get("partial_json", ""))
        elif dtype == "thinking_delta":
            block["thinking"] = block.get("thinking", "") + delta["thinking"]
        elif dtype == "signature_delta":
            block["signature"] = block.get("signature", "") + delta["signature"]
        else:
            logger.debug("ignoring unknown delta type %r", dtype)
        return None

    def _finish_block(self, index: int) -> None:
        state = self._blocks.get(index)
        if state is None:
            raise StreamProtocolError(f"stop for unknown content block {index}")
        if state.block.get("type") == "tool_use" and state.partial_json:
            raw = "".join(state.partial_json)
            try:
                state.block["input"] = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError as exc:
                raise StreamProtocolError(f"tool_use block {index} has invalid JSON input") from exc

    def result(self) -> MessageResponse:
        if self._message is None:
            raise StreamProtocolError("stream ended before message_start")
        if not self.done:
            raise StreamProtocolError("stream ended before message_stop")
        message = dict(self._message)
        message["content"] = [self._blocks[i].block for i in sorted(self._blocks)]
        message["stop_reason"] = self.stop_reason
        message["stop_sequence"] = self.stop_sequence
        message["usage"] = self._usage.model_dump()
        return MessageResponse.model_validate(message)
