"""Standards-compliant MCP server: diagnostics + read-only SQL + root-confined repo reading.

Run it over stdio (the default; a host such as Claude Desktop/Claude Code, or our raw
client, spawns it as a subprocess and speaks newline-delimited JSON-RPC 2.0 on
stdin/stdout)::

    python -m m09_multi_agent_mcp.mcp_server --db /tmp/sales.db --seed-db \
        --repo-root modules/m09_multi_agent_mcp/labs/sample_repo

or over Streamable HTTP (one ``/mcp`` endpoint, POST for requests, optional SSE
streams for server->client messages)::

    python -m m09_multi_agent_mcp.mcp_server --transport streamable-http --port 8765 --db /tmp/sales.db

Golden rule for stdio servers: **stdout belongs to the protocol**.  Every log line goes
to stderr; a single stray ``print`` corrupts the JSON-RPC stream.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .sales_db import seed_database
from .toolsuite import ToolSuite, ToolSuiteConfig

logger = logging.getLogger(__name__)

SERVER_NAME = "m09-ops-server"
SERVER_VERSION = "1.0.0"
INSTRUCTIONS = (
    "Operations server for the m09 course. Diagnostics tools describe the host. "
    "query_database runs one parameterized, read-only SQLite SELECT. "
    "Repository tools read files confined to the configured repository root."
)

_READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


def build_server(config: ToolSuiteConfig) -> MCPServer:
    """Create the MCP server and register only the tools whose backing resource exists."""
    suite = ToolSuite(config)
    server: MCPServer = MCPServer(SERVER_NAME, version=SERVER_VERSION, instructions=INSTRUCTIONS, log_level="WARNING")

    server.add_tool(suite.system_diagnostics, title="System diagnostics", annotations=_READ_ONLY)
    server.add_tool(suite.disk_usage, title="Disk usage", annotations=_READ_ONLY)
    if config.db_path is not None:
        server.add_tool(suite.list_tables, title="List database tables", annotations=_READ_ONLY)
        server.add_tool(suite.query_database, title="Read-only SQL query", annotations=_READ_ONLY)
    if config.repo_root is not None:
        server.add_tool(suite.list_repo_files, title="List repository files", annotations=_READ_ONLY)
        server.add_tool(suite.read_repo_file, title="Read repository file", annotations=_READ_ONLY)
        server.add_tool(suite.search_repo, title="Search repository", annotations=_READ_ONLY)

    @server.resource("diag://health", name="health", mime_type="application/json")
    def health() -> str:
        """Server health: which backends are configured and which tools are enabled."""
        return suite.health().model_dump_json(indent=2)

    if config.db_path is not None:

        @server.resource("db://schema", name="database_schema", mime_type="text/plain")
        def database_schema() -> str:
            """CREATE TABLE statements for the analytics database (for prompt context)."""
            return suite._require_db().schema_ddl()

    @server.prompt(name="triage_bug", title="Triage a bug report")
    def triage_bug(issue_text: str) -> str:
        """A reusable prompt template that turns an issue body into a triage request."""
        return (
            "You are a senior engineer triaging a production bug.\n"
            "1. Extract the exception type, message and the innermost frame that belongs to this repository.\n"
            "2. Use search_repo / read_repo_file to read that code.\n"
            "3. Explain the root cause in two sentences and name the file and line.\n\n"
            f"<issue>\n{issue_text}\n</issue>"
        )

    logger.info("built %s with tools=%s", SERVER_NAME, json.dumps(suite.enabled_tools()))
    return server


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="m09 MCP operations server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address (streamable-http only)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (streamable-http only)")
    parser.add_argument("--db", type=Path, default=None, help="SQLite database file to expose read-only")
    parser.add_argument("--seed-db", action="store_true", help="(re)create the demo database at --db first")
    parser.add_argument("--repo-root", type=Path, default=None, help="repository root the repo tools are confined to")
    parser.add_argument("--max-rows", type=int, default=200)
    parser.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    # stderr only: stdout is the JSON-RPC channel for the stdio transport.
    logging.basicConfig(stream=sys.stderr, level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.seed_db:
        if args.db is None:
            logger.error("--seed-db requires --db")
            return 2
        seed_database(args.db)
    if args.db is not None and not args.db.is_file():
        logger.error("database %s does not exist (pass --seed-db to create the demo database)", args.db)
        return 2
    if args.repo_root is not None and not args.repo_root.is_dir():
        logger.error("repository root %s is not a directory", args.repo_root)
        return 2
    server = build_server(ToolSuiteConfig(db_path=args.db, repo_root=args.repo_root, max_rows=args.max_rows))
    if args.transport == "stdio":
        server.run("stdio")
    else:
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            logger.warning("binding MCP over HTTP to %s: put it behind TLS + authentication", args.host)
        server.run("streamable-http", host=args.host, port=args.port, streamable_http_path="/mcp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
