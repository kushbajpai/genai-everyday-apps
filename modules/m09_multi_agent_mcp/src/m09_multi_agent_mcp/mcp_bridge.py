"""Bridge MCP tools into Claude's Messages API tool-use loop.

MCP and the Claude API describe tools almost identically, which is no accident:

=================  ==========================  ===============================
concept            MCP ``tools/list``          Claude ``tools=[...]``
=================  ==========================  ===============================
identifier         ``name``                    ``name`` (``^[a-zA-Z0-9_-]{1,64}$``)
documentation      ``description``             ``description``
argument schema    ``inputSchema``             ``input_schema``
result             ``CallToolResult``          ``tool_result`` content block
error flag         ``isError``                 ``is_error``
=================  ==========================  ===============================

This module does the mapping (with name namespacing so two servers can both expose
``search``), runs a manual agentic loop that executes ``tool_use`` blocks against an
MCP session, and builds the alternative: a request that lets the **Claude API's MCP
connector** call a remote (HTTP) MCP server for you, with no client-side loop.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .llm import DEFAULT_MODEL, Effort, LLMError, LLMRefusalError, LLMTruncatedError

logger = logging.getLogger(__name__)

CLAUDE_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MCP_CONNECTOR_BETA = "mcp-client-2025-11-20"


class ToolCaller(Protocol):
    """Anything that can execute an MCP tool and return its raw ``CallToolResult`` dict."""

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]: ...


class MessagesAPI(Protocol):
    """The slice of ``anthropic.Anthropic().beta.messages`` the loop needs (fakes implement it)."""

    def create(self, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class BridgedTool:
    claude_name: str
    mcp_name: str
    server: str
    definition: dict[str, Any]


def _claude_safe_name(server: str, tool: str) -> str:
    raw = f"{server}__{tool}" if server else tool
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return safe[:64]


def _clean_schema(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """MCP guarantees an object schema; Claude requires one.  Drop decorative ``title`` keys."""
    cleaned: dict[str, Any] = dict(schema or {"type": "object", "properties": {}})
    cleaned.setdefault("type", "object")
    cleaned.setdefault("properties", {})
    cleaned.pop("title", None)
    if cleaned["type"] != "object":
        raise ValueError(f"tool input schema must be an object schema, got {cleaned['type']!r}")
    return cleaned


def mcp_tools_to_claude(tools: Sequence[Mapping[str, Any]], *, server: str = "") -> list[BridgedTool]:
    """Convert ``tools/list`` entries into Claude tool definitions.

    ``server`` namespaces the Claude-facing name (``ops__query_database``) so multiple
    MCP servers can be mounted without collisions; the mapping back is kept on
    :class:`BridgedTool`.
    """
    bridged: list[BridgedTool] = []
    seen: set[str] = set()
    for tool in tools:
        mcp_name = str(tool["name"])
        claude_name = _claude_safe_name(server, mcp_name)
        if not CLAUDE_TOOL_NAME.match(claude_name):
            raise ValueError(f"cannot derive a valid Claude tool name from {mcp_name!r}")
        if claude_name in seen:
            raise ValueError(f"duplicate tool name after namespacing: {claude_name}")
        seen.add(claude_name)
        description = str(tool.get("description") or tool.get("title") or mcp_name)
        annotations = tool.get("annotations") or {}
        if annotations.get("readOnlyHint"):
            description += " (read-only)"
        definition = {"name": claude_name, "description": description, "input_schema": _clean_schema(tool.get("inputSchema"))}
        bridged.append(BridgedTool(claude_name=claude_name, mcp_name=mcp_name, server=server, definition=definition))
    return bridged


def mcp_result_to_tool_result(tool_use_id: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """Map an MCP ``CallToolResult`` to a Claude ``tool_result`` block.

    Text blocks pass through.  If the server returned only ``structuredContent`` we
    serialize it, because the model can only read what is in ``content``.
    """
    blocks: list[dict[str, Any]] = []
    for item in result.get("content", []) or []:
        if item.get("type") == "text":
            blocks.append({"type": "text", "text": str(item.get("text", ""))})
        elif item.get("type") == "image" and item.get("data"):
            blocks.append(
                {"type": "image", "source": {"type": "base64", "media_type": item.get("mimeType", "image/png"), "data": item["data"]}}
            )
        else:
            blocks.append({"type": "text", "text": json.dumps(item, sort_keys=True)})
    if not blocks and result.get("structuredContent") is not None:
        blocks.append({"type": "text", "text": json.dumps(result["structuredContent"], sort_keys=True)})
    if not blocks:
        blocks.append({"type": "text", "text": "(tool returned no content)"})
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": blocks, "is_error": bool(result.get("isError"))}


@dataclass
class ToolInvocation:
    claude_name: str
    mcp_name: str
    arguments: dict[str, Any]
    is_error: bool


@dataclass
class LoopResult:
    final_text: str
    turns: int
    invocations: list[ToolInvocation] = field(default_factory=list)
    stop_reason: str = ""


class ClaudeMCPToolLoop:
    """Manual agentic loop: Claude decides, the MCP server executes, repeat until ``end_turn``."""

    def __init__(
        self,
        messages_api: MessagesAPI,
        caller: ToolCaller,
        tools: Sequence[BridgedTool],
        *,
        model: str = DEFAULT_MODEL,
        effort: Effort = "medium",
        max_tokens: int = 16_000,
        max_turns: int = 8,
        system: str = "You are an operations assistant. Use the tools to answer; never guess numbers.",
        request_extras: Mapping[str, Any] | None = None,
    ) -> None:
        self._api = messages_api
        self._caller = caller
        self._tools = {tool.claude_name: tool for tool in tools}
        self._model = model
        self._effort: Effort = effort
        self._max_tokens = max_tokens
        self._max_turns = max_turns
        self._system = system
        # e.g. {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} for live calls
        self._extras = dict(request_extras or {})

    def run(self, user_prompt: str) -> LoopResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        invocations: list[ToolInvocation] = []
        for turn in range(1, self._max_turns + 1):
            response = self._api.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=self._system,
                messages=messages,
                tools=[tool.definition for tool in self._tools.values()],
                tool_choice={"type": "auto"},  # forced "any"/"tool" is rejected on claude-opus-5-5
                thinking={"type": "adaptive"},
                output_config={"effort": self._effort},
                **self._extras,
            )
            stop_reason = response.stop_reason
            if stop_reason == "refusal":
                raise LLMRefusalError("model refused during the MCP tool loop")
            if stop_reason == "max_tokens":
                raise LLMTruncatedError("model hit max_tokens during the MCP tool loop")
            # Append the assistant turn verbatim (thinking blocks included) - never rebuild it.
            messages.append({"role": "assistant", "content": response.content})
            if stop_reason == "pause_turn":
                continue
            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if stop_reason != "tool_use" or not tool_uses:
                text = "".join(block.text for block in response.content if block.type == "text")
                return LoopResult(final_text=text, turns=turn, invocations=invocations, stop_reason=str(stop_reason))
            results: list[dict[str, Any]] = []
            for block in tool_uses:  # every tool_result goes back in ONE user message
                results.append(self._execute(block.id, block.name, dict(block.input), invocations))
            messages.append({"role": "user", "content": results})
        raise LLMError(f"tool loop did not finish within {self._max_turns} turns")

    def _execute(self, tool_use_id: str, name: str, arguments: dict[str, Any], log: list[ToolInvocation]) -> dict[str, Any]:
        bridged = self._tools.get(name)
        if bridged is None:
            log.append(ToolInvocation(claude_name=name, mcp_name="?", arguments=arguments, is_error=True))
            return {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True, "content": f"unknown tool {name!r}"}
        try:
            result = self._caller.call_tool(bridged.mcp_name, arguments)
        except Exception as exc:  # transport failure: report to the model instead of crashing the loop
            logger.warning("MCP call %s failed: %s", bridged.mcp_name, exc)
            result = {"content": [{"type": "text", "text": f"tool transport error: {exc}"}], "isError": True}
        tool_result = mcp_result_to_tool_result(tool_use_id, result)
        log.append(ToolInvocation(claude_name=name, mcp_name=bridged.mcp_name, arguments=arguments, is_error=tool_result["is_error"]))
        return tool_result


def build_mcp_connector_request(
    *,
    server_url: str,
    server_name: str,
    prompt: str,
    authorization_token: str | None = None,
    allowed_tools: Sequence[str] | None = None,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 16_000,
) -> dict[str, Any]:
    """Keyword arguments for ``client.beta.messages.create`` using the API's MCP connector.

    With the connector, Anthropic's servers act as the MCP client: they connect to a
    *remote* (public HTTPS, Streamable HTTP) MCP server, list its tools and run them
    inside a single API call.  It needs BOTH halves: an ``mcp_servers`` entry and a
    matching ``mcp_toolset`` in ``tools``.  A local stdio server cannot be reached this
    way - use :class:`ClaudeMCPToolLoop` (or the SDK's ``anthropic.lib.tools.mcp``
    helpers) for those.
    """
    if not server_url.startswith("https://"):
        raise ValueError("the MCP connector only reaches servers over public HTTPS URLs")
    server: dict[str, Any] = {"type": "url", "url": server_url, "name": server_name}
    if authorization_token:
        server["authorization_token"] = authorization_token
    toolset: dict[str, Any] = {"type": "mcp_toolset", "mcp_server_name": server_name}
    if allowed_tools is not None:
        toolset["default_config"] = {"enabled": False}
        toolset["configs"] = {name: {"enabled": True} for name in allowed_tools}
    return {
        "model": model,
        "max_tokens": max_tokens,
        "betas": [MCP_CONNECTOR_BETA],
        "mcp_servers": [server],
        "tools": [toolset],
        "messages": [{"role": "user", "content": prompt}],
    }
