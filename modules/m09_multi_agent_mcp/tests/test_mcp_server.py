"""The MCP server, exercised over a REAL stdio subprocess, in-process via the SDK, and over HTTP."""

from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path

import anyio
import pytest
from mcp import Client

from m09_multi_agent_mcp.jsonrpc_client import (
    MCPClientError,
    JsonRpcError,
    RawStdioMCPClient,
    ToolExecutionError,
)
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.mcp_server import build_server
from m09_multi_agent_mcp.toolsuite import DirectToolCaller, ToolCallError, ToolSuite, ToolSuiteConfig

EXPECTED_TOOLS = [
    "system_diagnostics",
    "disk_usage",
    "list_tables",
    "query_database",
    "list_repo_files",
    "read_repo_file",
    "search_repo",
]


def test_stdio_subprocess_handshake_and_tools_call(sales_db: Path, sample_repo: Path) -> None:
    with RawStdioMCPClient(server_command(db=sales_db, repo_root=sample_repo), env=server_env()) as client:
        info = client.initialize()
        assert info.protocol_version == "2025-11-25"
        assert info.server_name == "m09-ops-server"
        assert "tools" in info.capabilities and "resources" in info.capabilities

        tools = client.list_tools()
        assert [t["name"] for t in tools] == EXPECTED_TOOLS
        query = next(t for t in tools if t["name"] == "query_database")
        assert query["inputSchema"]["required"] == ["sql"]
        assert query["annotations"]["readOnlyHint"] is True
        assert "outputSchema" in query

        result = client.call_tool("query_database", {"sql": "SELECT name FROM regions WHERE id = ?", "params": [3]})
        assert result["isError"] is False
        assert result["structuredContent"]["rows"] == [["APAC"]]
        assert result["content"][0]["type"] == "text"

        denied = client.call_tool("query_database", {"sql": "DELETE FROM orders"})
        assert denied["isError"] is True and "QueryRejectedError" in denied["content"][0]["text"]
        with pytest.raises(ToolExecutionError, match="escapes"):
            client.call_tool_structured("read_repo_file", {"path": "../../etc/passwd"})
        with pytest.raises(JsonRpcError) as excinfo:
            client.request("no/such/method")
        assert excinfo.value.code == -32601

        resource = client.request("resources/read", {"uri": "diag://health"})
        assert '"status": "ok"' in resource["contents"][0]["text"]

    kinds = [(f.direction, f.message.get("method")) for f in client.frames[:3]]
    assert kinds == [("->", "initialize"), ("<-", None), ("->", "notifications/initialized")]
    assert all(f.message["jsonrpc"] == "2.0" for f in client.frames)
    ids = [f.message["id"] for f in client.frames if f.direction == "->" and "id" in f.message]
    assert ids == sorted(set(ids))  # request ids are unique and increasing


def test_stdio_server_exits_cleanly_on_stdin_close(sample_repo: Path) -> None:
    client = RawStdioMCPClient(server_command(repo_root=sample_repo), env=server_env())
    client.start()
    client.initialize()
    assert client.close() == 0


def test_raw_client_reports_dead_server() -> None:
    import sys

    client = RawStdioMCPClient([sys.executable, "-c", "import sys; sys.exit(3)"], request_timeout_s=5)
    client.start()
    with pytest.raises(MCPClientError):
        client.initialize()
    client.close()


def test_server_refuses_to_start_without_database(tmp_path: Path) -> None:
    proc = subprocess.run(
        server_command(db=tmp_path / "missing.db"), env=server_env(), capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 2
    assert proc.stdout == ""  # nothing but protocol may ever reach stdout


def test_sdk_client_in_process(sales_db: Path, sample_repo: Path) -> None:
    server = build_server(ToolSuiteConfig(db_path=sales_db, repo_root=sample_repo))

    async def scenario() -> None:
        async with Client(server, mode="legacy") as client:
            names = [t.name for t in (await client.list_tools()).tools]
            assert names == EXPECTED_TOOLS
            result = await client.call_tool("search_repo", {"pattern": "len(totals)"})
            assert result.structured_content["matches"][0]["path"] == "inventory/pricing.py"
            prompt = await client.get_prompt("triage_bug", {"issue_text": "boom"})
            assert "boom" in prompt.messages[0].content.text
            schema = await client.read_resource("db://schema")
            assert "CREATE TABLE orders" in schema.contents[0].text

    anyio.run(scenario)


def test_tools_are_registered_only_when_backed(sample_repo: Path) -> None:
    server = build_server(ToolSuiteConfig(repo_root=sample_repo))

    async def scenario() -> list[str]:
        async with Client(server, mode="legacy") as client:
            return [t.name for t in (await client.list_tools()).tools]

    assert "query_database" not in anyio.run(scenario)


def test_direct_tool_caller_matches_wire_shape(sales_db: Path) -> None:
    caller = DirectToolCaller(ToolSuite(ToolSuiteConfig(db_path=sales_db)))
    assert caller.call_tool("query_database", {"sql": "SELECT 1 AS one"})["rows"] == [[1]]
    with pytest.raises(ToolCallError, match="Unknown tool"):
        caller.call_tool("read_repo_file", {"path": "x"})
    with pytest.raises(ToolCallError, match="QueryRejectedError"):
        caller.call_tool("query_database", {"sql": "DROP TABLE orders"})


def test_streamable_http_transport(sales_db: Path) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = server_command(db=sales_db)
    cmd[cmd.index("stdio")] = "streamable-http"
    proc = subprocess.Popen([*cmd, "--port", str(port)], env=server_env(), stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                if time.monotonic() > deadline:
                    pytest.fail("HTTP server did not start")
                time.sleep(0.1)

        async def scenario() -> None:
            async with Client(f"http://127.0.0.1:{port}/mcp", mode="legacy") as client:
                result = await client.call_tool("query_database", {"sql": "SELECT COUNT(*) FROM orders"})
                assert result.structured_content["rows"] == [[240]]

        anyio.run(scenario)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
