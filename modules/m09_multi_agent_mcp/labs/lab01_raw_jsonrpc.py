"""Lab 1 - Speak raw JSON-RPC 2.0 to the MCP server and print every wire frame.

    python labs/lab01_raw_jsonrpc.py [--full]
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import _bootstrap
from m09_multi_agent_mcp.jsonrpc_client import JsonRpcError, RawStdioMCPClient, WireFrame
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.sales_db import seed_database


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="print frames without truncation")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    limit = None if args.full else 200

    def show(frame: WireFrame) -> None:
        print(frame.render(limit))

    with tempfile.TemporaryDirectory() as tmp:
        db = seed_database(Path(tmp) / "sales.db")
        command = server_command(db=db, repo_root=_bootstrap.SAMPLE_REPO)
        with RawStdioMCPClient(command, env=server_env(), on_frame=show) as client:
            print("== 1. lifecycle: initialize -> notifications/initialized")
            info = client.initialize()
            print(f"   negotiated {info.protocol_version} with {info.server_name} {info.server_version}")

            print("== 2. discovery: tools/list")
            tools = client.list_tools()
            print(f"   {len(tools)} tools: {', '.join(t['name'] for t in tools)}")

            print("== 3. tools/call query_database (parameterized)")
            result = client.call_tool(
                "query_database",
                {"sql": "SELECT name FROM regions WHERE id IN (?, ?) ORDER BY id", "params": [1, 4]},
            )
            print(f"   isError={result['isError']} rows={result['structuredContent']['rows']}")

            print("== 4. tools/call with a write statement -> tool error (isError), not protocol error")
            result = client.call_tool("query_database", {"sql": "DROP TABLE orders"})
            print(f"   isError={result['isError']}")

            print("== 5. tools/call escaping the repo root -> tool error")
            result = client.call_tool("read_repo_file", {"path": "../../../../etc/passwd"})
            print(f"   isError={result['isError']}")

            print("== 6. unknown method -> JSON-RPC protocol error")
            try:
                client.request("tools/destroy")
            except JsonRpcError as exc:
                print(f"   JsonRpcError code={exc.code} message={exc.message!r}")
        print(f"== server exited; {len(client.frames)} frames exchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
