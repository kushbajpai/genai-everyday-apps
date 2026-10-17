"""Helpers to launch the MCP server as a subprocess (used by labs and tests)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_SRC = Path(__file__).resolve().parent.parent


def server_command(*, db: Path | None = None, repo_root: Path | None = None, extra: list[str] | None = None) -> list[str]:
    """argv that starts the ops server over stdio with the current interpreter."""
    cmd = [sys.executable, "-m", "m09_multi_agent_mcp.mcp_server", "--transport", "stdio"]
    if db is not None:
        cmd += ["--db", str(db)]
    if repo_root is not None:
        cmd += ["--repo-root", str(repo_root)]
    return cmd + list(extra or [])


def server_env() -> dict[str, str]:
    """Environment for the child: inherit, but make sure the package is importable.

    The parent's environment is passed explicitly because MCP hosts (Claude Desktop,
    the SDK's ``stdio_client``) do NOT forward your shell environment by default.
    """
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PACKAGE_SRC), existing) if p)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
