"""Lab 3 - Connect an LLM client (Claude) to the local MCP server and watch the wire.

    python labs/lab03_claude_over_mcp.py            # offline: scripted Claude, real MCP server
    python labs/lab03_claude_over_mcp.py --live     # real claude-opus-5-5 (needs ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import _bootstrap
from m09_multi_agent_mcp.jsonrpc_client import RawStdioMCPClient, WireFrame
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.llm import AnthropicStructuredLLM
from m09_multi_agent_mcp.mcp_bridge import ClaudeMCPToolLoop, build_mcp_connector_request, mcp_tools_to_claude
from m09_multi_agent_mcp.offline import ops_assistant_script
from m09_multi_agent_mcp.sales_db import seed_database

QUESTION = "Which region had the highest 2025 revenue, and what Python version is the ops server running?"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="call the real Claude API")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    frames_on = {"enabled": False}

    def show(frame: WireFrame) -> None:
        if frames_on["enabled"]:
            print("   " + frame.render(160))

    with tempfile.TemporaryDirectory() as tmp:
        db = seed_database(Path(tmp) / "sales.db")
        with RawStdioMCPClient(server_command(db=db), env=server_env(), on_frame=show) as mcp:
            mcp.initialize()
            bridged = mcp_tools_to_claude(mcp.list_tools(), server="ops")
            print("Claude tool definitions bridged from MCP tools/list:")
            for tool in bridged:
                print(f"  {tool.claude_name:<26} <- {tool.mcp_name}")
            definition = next(t.definition for t in bridged if t.mcp_name == "query_database")
            schema = definition["input_schema"]
            print(f"  example: name={definition['name']!r} required={schema['required']} "
                  f"properties={sorted(schema['properties'])}")

            if args.live:
                import anthropic

                api = anthropic.Anthropic().beta.messages
                extras = {"betas": [AnthropicStructuredLLM.FALLBACK_BETA], "fallbacks": "default"}
            else:
                api, extras = ops_assistant_script(), {}
            loop = ClaudeMCPToolLoop(api, mcp, bridged, request_extras=extras)
            print(f"\nUSER: {QUESTION}")
            frames_on["enabled"] = True
            result = loop.run(QUESTION)
            frames_on["enabled"] = False
            for call in result.invocations:
                print(f"tool_use -> {call.claude_name} (MCP {call.mcp_name}) is_error={call.is_error}")
            print(f"\nCLAUDE ({result.turns} turns, stop_reason={result.stop_reason}): {result.final_text}")

    request = build_mcp_connector_request(
        server_url="https://mcp.example.com/mcp", server_name="ops", prompt=QUESTION, allowed_tools=["query_database"]
    )
    print("\nSame tools via the Claude API MCP connector (remote HTTPS servers only):")
    print(json.dumps({k: request[k] for k in ("betas", "mcp_servers", "tools")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
