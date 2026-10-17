"""Lab 2 - The same server through the official MCP Python SDK (stdio or Streamable HTTP).

    python labs/lab02_sdk_client.py                       # stdio (spawns the server)
    python labs/lab02_sdk_client.py --transport http      # spawns it on 127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import anyio
import _bootstrap
from mcp import Client, StdioServerParameters
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.sales_db import seed_database


async def exercise(target: StdioServerParameters | str, mode: str) -> None:
    async with Client(target, mode=mode) as client:
        print(f"connected: {client.server_info.name} {client.server_info.version} (protocol {client.protocol_version})")
        tools = await client.list_tools()
        for tool in tools.tools:
            hint = "read-only" if tool.annotations and tool.annotations.read_only_hint else "may write"
            print(f"  tool {tool.name:<20} {hint:<9} args={sorted(tool.input_schema.get('properties', {}))}")
        schema = await client.read_resource("db://schema")
        print(f"resource db://schema -> {len(schema.contents[0].text.splitlines())} CREATE TABLE statements")
        prompt = await client.get_prompt("triage_bug", {"issue_text": "ZeroDivisionError in pricing.py"})
        print(f"prompt triage_bug -> {len(prompt.messages)} message(s), role={prompt.messages[0].role}")
        result = await client.call_tool(
            "query_database",
            {
                "sql": "SELECT category, COUNT(*) AS n FROM products GROUP BY category ORDER BY category",
                "params": [],
            },
        )
        print(f"query_database -> isError={result.is_error} rows={result.structured_content['rows']}")
        found = await client.call_tool("search_repo", {"pattern": "len(totals)"})
        for match in found.structured_content["matches"]:
            print(f"search_repo -> {match['path']}:{match['line']}  {match['text']}")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        db = seed_database(Path(tmp) / "sales.db")
        if args.transport == "stdio":
            cmd = server_command(db=db, repo_root=_bootstrap.SAMPLE_REPO)
            params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=server_env())
            anyio.run(exercise, params, "legacy")
            return 0
        port = free_port()
        cmd = server_command(db=db, repo_root=_bootstrap.SAMPLE_REPO)
        cmd[cmd.index("stdio")] = "streamable-http"
        proc = subprocess.Popen([*cmd, "--port", str(port)], env=server_env(), stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.1)
            anyio.run(exercise, f"http://127.0.0.1:{port}/mcp", "auto")
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
