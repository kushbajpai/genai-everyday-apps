"""A minimal, from-scratch MCP client over stdio - so you can SEE the protocol.

The official SDK (``mcp.Client``) is what you ship.  This client exists to make the
wire format tangible: every frame in either direction is captured as a
:class:`WireFrame` and can be printed as it flows.

stdio transport in one paragraph: the client launches the server as a subprocess;
each JSON-RPC message is one UTF-8 JSON object on one line (no embedded newlines),
client->server on the child's stdin, server->client on its stdout.  stderr is free
for logs.  The lifecycle is::

    -> initialize (request, id=1)          protocolVersion + capabilities + clientInfo
    <- result (id=1)                       negotiated protocolVersion + server capabilities
    -> notifications/initialized           (notification: no id, no response)
    -> tools/list, tools/call, ...         normal operation (ids keep increasing)
    close stdin -> server exits            shutdown (then SIGTERM, then SIGKILL)
"""

from __future__ import annotations

import itertools
import json
import logging
import queue
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

JSONRPC_VERSION = "2.0"
DEFAULT_PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")

# Standard JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


@dataclass(frozen=True)
class WireFrame:
    """One JSON-RPC message as it crossed the pipe."""

    direction: Literal["->", "<-"]
    message: dict[str, Any]

    @property
    def kind(self) -> str:
        if "method" in self.message:
            return "request" if "id" in self.message else "notification"
        return "error" if "error" in self.message else "result"

    def render(self, max_chars: int | None = 240) -> str:
        text = json.dumps(self.message, separators=(",", ":"), sort_keys=False)
        if max_chars is not None and len(text) > max_chars:
            text = f"{text[:max_chars]}...(+{len(text) - max_chars} chars)"
        return f"{self.direction} {text}"


class MCPClientError(RuntimeError):
    """Transport-level or lifecycle failure (process died, timeout, bad framing)."""


class JsonRpcError(MCPClientError):
    """The server answered a request with a JSON-RPC ``error`` object."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"JSON-RPC error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


class ToolExecutionError(MCPClientError):
    """``tools/call`` succeeded at the protocol level but the tool reported ``isError: true``."""

    def __init__(self, tool: str, text: str) -> None:
        super().__init__(f"tool {tool!r} failed: {text}")
        self.tool = tool
        self.text = text


@dataclass
class InitializeOutcome:
    protocol_version: str
    server_name: str
    server_version: str
    capabilities: dict[str, Any]
    instructions: str | None


@dataclass
class RawStdioMCPClient:
    """Synchronous MCP client speaking raw JSON-RPC 2.0 over a subprocess's stdio."""

    command: Sequence[str]
    env: Mapping[str, str] | None = None
    cwd: str | None = None
    request_timeout_s: float = 15.0
    on_frame: Callable[[WireFrame], None] | None = None
    client_name: str = "m09-raw-client"
    client_version: str = "1.0.0"

    frames: list[WireFrame] = field(default_factory=list, init=False)
    notifications: list[dict[str, Any]] = field(default_factory=list, init=False)
    stderr_tail: deque[str] = field(default_factory=lambda: deque(maxlen=200), init=False)
    server: InitializeOutcome | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._ids = itertools.count(1)
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------------ process
    def start(self) -> None:
        if self._proc is not None:
            raise MCPClientError("client already started")
        logger.debug("spawning MCP server: %s", " ".join(self.command))
        self._proc = subprocess.Popen(
            list(self.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=dict(self.env) if self.env is not None else None,
            cwd=self.cwd,
        )
        threading.Thread(target=self._read_stdout, name="mcp-stdout", daemon=True).start()
        threading.Thread(target=self._read_stderr, name="mcp-stderr", daemon=True).start()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                # A non-JSON line on stdout is a server bug (usually a stray print()).
                logger.error("server wrote non-JSON to stdout: %r", line[:200])
                continue
            if not isinstance(message, dict):
                logger.error("ignoring non-object JSON-RPC frame: %r", line[:200])
                continue
            self._record("<-", message)
            self._inbox.put(message)
        self._inbox.put(None)  # EOF sentinel: the server closed stdout / exited

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:  # drain continuously or the child blocks on a full pipe
            self.stderr_tail.append(line.rstrip())

    def _record(self, direction: Literal["->", "<-"], message: dict[str, Any]) -> None:
        frame = WireFrame(direction=direction, message=message)
        self.frames.append(frame)
        if self.on_frame is not None:
            try:
                self.on_frame(frame)
            except Exception:  # an observer bug must never break the transport
                logger.exception("on_frame callback failed")

    def _send(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise MCPClientError(f"server process is not running; stderr tail: {list(self.stderr_tail)[-5:]}")
        payload = json.dumps(message, separators=(",", ":"))
        if "\n" in payload:  # json.dumps escapes newlines inside strings, so this never fires
            raise MCPClientError("stdio frames must not contain raw newlines")
        with self._write_lock:
            self._record("->", message)
            try:
                self._proc.stdin.write(payload + "\n")
                self._proc.stdin.flush()
            except BrokenPipeError as exc:
                raise MCPClientError("server closed its stdin (crashed?)") from exc

    # ---------------------------------------------------------------- JSON-RPC
    def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        message: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            message["params"] = dict(params)
        self._send(message)

    def request(self, method: str, params: Mapping[str, Any] | None = None, *, timeout_s: float | None = None) -> Any:
        request_id = next(self._ids)
        message: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": request_id, "method": method}
        if params is not None:
            message["params"] = dict(params)
        self._send(message)
        deadline = time.monotonic() + (timeout_s or self.request_timeout_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # Tell the server we gave up so it can stop work (spec: notifications/cancelled).
                self.notify("notifications/cancelled", {"requestId": request_id, "reason": "client timeout"})
                raise MCPClientError(f"timed out after {timeout_s or self.request_timeout_s:.1f}s waiting for {method}")
            try:
                incoming = self._inbox.get(timeout=remaining)
            except queue.Empty:
                continue
            if incoming is None:
                raise MCPClientError(f"server exited while waiting for {method}; stderr: {list(self.stderr_tail)[-5:]}")
            if "method" in incoming:
                self._handle_server_message(incoming)
                continue
            if incoming.get("id") != request_id:
                logger.warning("dropping response for unknown id %r", incoming.get("id"))
                continue
            if "error" in incoming:
                err = incoming["error"]
                raise JsonRpcError(int(err.get("code", INTERNAL_ERROR)), str(err.get("message", "")), err.get("data"))
            return incoming.get("result")

    def _handle_server_message(self, message: dict[str, Any]) -> None:
        """Server->client traffic: notifications are stored; requests must be answered."""
        if "id" not in message:
            self.notifications.append(message)
            return
        if message["method"] == "ping":
            self._send({"jsonrpc": JSONRPC_VERSION, "id": message["id"], "result": {}})
            return
        self._send(
            {
                "jsonrpc": JSONRPC_VERSION,
                "id": message["id"],
                "error": {"code": METHOD_NOT_FOUND, "message": f"client does not support {message['method']}"},
            }
        )

    # ---------------------------------------------------------------- lifecycle
    def initialize(self, protocol_version: str = DEFAULT_PROTOCOL_VERSION) -> InitializeOutcome:
        result = self.request(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
        )
        negotiated = result.get("protocolVersion")
        if negotiated not in SUPPORTED_PROTOCOL_VERSIONS:
            self.close()
            raise MCPClientError(f"server negotiated unsupported protocol version {negotiated!r}")
        info = result.get("serverInfo", {})
        self.server = InitializeOutcome(
            protocol_version=negotiated,
            server_name=str(info.get("name", "")),
            server_version=str(info.get("version", "")),
            capabilities=dict(result.get("capabilities", {})),
            instructions=result.get("instructions"),
        )
        self.notify("notifications/initialized")
        return self.server

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            result = self.request("tools/list", {"cursor": cursor} if cursor else None)
            tools.extend(result.get("tools", []))
            cursor = result.get("nextCursor")
            if not cursor:
                return tools

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return the raw ``CallToolResult`` (``content``, ``structuredContent``, ``isError``)."""
        return dict(self.request("tools/call", {"name": name, "arguments": dict(arguments or {})}))

    def call_tool_structured(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Call a tool and return ``structuredContent``; raise :class:`ToolExecutionError` on ``isError``."""
        result = self.call_tool(name, arguments)
        if result.get("isError"):
            text = " ".join(b.get("text", "") for b in result.get("content", []) if b.get("type") == "text")
            raise ToolExecutionError(name, text)
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        texts = [b.get("text", "") for b in result.get("content", []) if b.get("type") == "text"]
        return {"result": "\n".join(texts)}

    def close(self, timeout_s: float = 5.0) -> int | None:
        """Graceful shutdown per the spec: close stdin, wait, then SIGTERM, then SIGKILL."""
        proc = self._proc
        if proc is None:
            return None
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            logger.warning("server did not exit after stdin close; terminating")
            proc.terminate()
            try:
                return proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()

    def __enter__(self) -> RawStdioMCPClient:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class RawClientToolCaller:
    """Adapter giving agents the ``call_tool(name, args) -> dict`` shape over a live MCP session."""

    def __init__(self, client: RawStdioMCPClient) -> None:
        self._client = client

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        from .toolsuite import ToolCallError

        try:
            return self._client.call_tool_structured(name, arguments)
        except ToolExecutionError as exc:
            raise ToolCallError(exc.text) from exc
        except JsonRpcError as exc:
            raise ToolCallError(f"protocol error {exc.code}: {exc.message}") from exc
