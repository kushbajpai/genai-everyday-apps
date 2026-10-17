from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from m09_multi_agent_mcp.jsonrpc_client import RawStdioMCPClient
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.llm import LLMError, LLMRefusalError
from m09_multi_agent_mcp.mcp_bridge import (
    MCP_CONNECTOR_BETA,
    ClaudeMCPToolLoop,
    build_mcp_connector_request,
    mcp_result_to_tool_result,
    mcp_tools_to_claude,
)
from m09_multi_agent_mcp.offline import ScriptedMessagesAPI, make_message, ops_assistant_script

MCP_TOOLS = [
    {
        "name": "query.database",
        "title": "Query",
        "description": "Run SQL",
        "inputSchema": {"type": "object", "title": "args", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
        "annotations": {"readOnlyHint": True},
    },
    {"name": "ping", "inputSchema": {"type": "object"}},
]


def test_tool_definitions_are_namespaced_and_valid() -> None:
    bridged = mcp_tools_to_claude(MCP_TOOLS, server="ops")
    first = bridged[0]
    assert first.claude_name == "ops__query_database"
    assert first.mcp_name == "query.database"
    assert first.definition["input_schema"] == {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}
    assert first.definition["description"].endswith("(read-only)")
    assert bridged[1].definition["description"] == "ping"
    assert bridged[1].definition["input_schema"]["properties"] == {}


def test_duplicate_names_after_namespacing_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        mcp_tools_to_claude([{"name": "a.b"}, {"name": "a_b"}])


def test_result_mapping() -> None:
    ok = mcp_result_to_tool_result("t1", {"content": [{"type": "text", "text": "hi"}], "isError": False})
    assert ok == {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "hi"}], "is_error": False}
    structured_only = mcp_result_to_tool_result("t2", {"content": [], "structuredContent": {"a": 1}})
    assert json.loads(structured_only["content"][0]["text"]) == {"a": 1}
    err = mcp_result_to_tool_result("t3", {"content": [{"type": "text", "text": "nope"}], "isError": True})
    assert err["is_error"] is True


class FakeCaller:
    def __init__(self, results: dict[str, dict[str, Any]]) -> None:
        self.results = results
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((name, dict(arguments or {})))
        if name not in self.results:
            raise ConnectionError("pipe closed")
        return self.results[name]


def test_loop_sends_all_tool_results_in_one_user_message() -> None:
    bridged = mcp_tools_to_claude(MCP_TOOLS, server="ops")
    caller = FakeCaller({"query.database": {"content": [{"type": "text", "text": "[[1]]"}], "isError": False}})
    api = ScriptedMessagesAPI(
        [
            make_message(
                [
                    {"type": "tool_use", "id": "a", "name": "ops__query_database", "input": {"sql": "SELECT 1"}},
                    {"type": "tool_use", "id": "b", "name": "ops__ping", "input": {}},
                    {"type": "tool_use", "id": "c", "name": "ops__missing", "input": {}},
                ],
                "tool_use",
            ),
            make_message([{"type": "text", "text": "done"}], "end_turn"),
        ]
    )
    result = ClaudeMCPToolLoop(api, caller, bridged).run("go")
    assert result.final_text == "done" and result.turns == 2
    second = api.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    blocks = second[-1]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["a", "b", "c"]
    assert [b["is_error"] for b in blocks] == [False, True, True]  # transport error + unknown tool reported, not raised
    assert caller.calls == [("query.database", {"sql": "SELECT 1"}), ("ping", {})]
    first = api.requests[0]
    assert first["tool_choice"] == {"type": "auto"}
    assert first["thinking"] == {"type": "adaptive"}
    assert "temperature" not in first


def test_loop_raises_on_refusal_and_turn_budget() -> None:
    bridged = mcp_tools_to_claude(MCP_TOOLS)
    with pytest.raises(LLMRefusalError):
        ClaudeMCPToolLoop(ScriptedMessagesAPI([make_message([], "refusal")]), FakeCaller({}), bridged).run("x")
    looping = [make_message([{"type": "tool_use", "id": f"t{i}", "name": "ping", "input": {}}], "tool_use") for i in range(3)]
    caller = FakeCaller({"ping": {"content": [{"type": "text", "text": "pong"}]}})
    with pytest.raises(LLMError, match="2 turns"):
        ClaudeMCPToolLoop(ScriptedMessagesAPI(looping), caller, bridged, max_turns=2).run("x")


def test_offline_assistant_against_real_stdio_server(sales_db: Path) -> None:
    with RawStdioMCPClient(server_command(db=sales_db), env=server_env()) as mcp:
        mcp.initialize()
        bridged = mcp_tools_to_claude(mcp.list_tools(), server="ops")
        result = ClaudeMCPToolLoop(ops_assistant_script(), mcp, bridged).run("which region?")
    assert "North America leads 2025 revenue with $404,951.50" in result.final_text
    assert [i.mcp_name for i in result.invocations] == ["system_diagnostics", "query_database"]
    tool_frames = [f for f in mcp.frames if f.message.get("method") == "tools/call"]
    assert len(tool_frames) == 2


def test_connector_request_has_both_halves() -> None:
    request = build_mcp_connector_request(
        server_url="https://mcp.example.com/mcp", server_name="ops", prompt="hi", authorization_token="tok", allowed_tools=["a"]
    )
    assert request["betas"] == [MCP_CONNECTOR_BETA]
    assert request["mcp_servers"] == [{"type": "url", "url": "https://mcp.example.com/mcp", "name": "ops", "authorization_token": "tok"}]
    assert request["tools"][0]["type"] == "mcp_toolset" and request["tools"][0]["mcp_server_name"] == "ops"
    assert request["tools"][0]["configs"] == {"a": {"enabled": True}}
    with pytest.raises(ValueError):
        build_mcp_connector_request(server_url="http://localhost:8765/mcp", server_name="ops", prompt="hi")
