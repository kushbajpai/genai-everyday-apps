"""The tool implementations exposed by the MCP server.

They live in a plain class, independent of any transport, so that

* the MCP server (:mod:`m09_multi_agent_mcp.mcp_server`) registers the bound methods,
* :class:`DirectToolCaller` can call the very same code in-process for unit tests,
* every tool returns a Pydantic model, which the MCP SDK turns into both an
  ``outputSchema`` (at ``tools/list``) and ``structuredContent`` (at ``tools/call``).

Anticipated failures raise :class:`mcp.server.mcpserver.exceptions.ToolError`, which
the SDK converts into ``isError: true`` results whose text the model can read and act
on.  Anything else is a crash: the SDK hides the message and logs the traceback.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from .repo_reader import FileList, FileSlice, RepoAccessError, RepoReader, SearchResult
from .sales_db import DatabaseSchema, QueryError, QueryResult, ReadOnlyQueryExecutor, SqlParam

logger = logging.getLogger(__name__)


class SystemDiagnostics(BaseModel):
    platform: str
    python_version: str
    cpu_count: int
    load_average: list[float] | None
    process_id: int
    server_uptime_s: float
    mcp_sdk_version: str


class DiskUsageEntry(BaseModel):
    label: str
    total_gb: float
    used_gb: float
    free_gb: float
    percent_used: float


class DiskUsageReport(BaseModel):
    entries: list[DiskUsageEntry]


class HealthReport(BaseModel):
    status: str
    database: str
    repository: str
    tools: list[str]


@dataclass
class ToolSuiteConfig:
    db_path: Path | None = None
    repo_root: Path | None = None
    max_rows: int = 200
    query_timeout_s: float = 2.0
    max_file_bytes: int = 256_000
    started_at: float = field(default_factory=time.monotonic)


def _mcp_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("mcp")
    except PackageNotFoundError:
        return "unknown"


class ToolSuite:
    """Transport-agnostic tool implementations (diagnostics, database, repository)."""

    def __init__(self, config: ToolSuiteConfig) -> None:
        self.config = config
        self._executor = (
            ReadOnlyQueryExecutor(config.db_path, max_rows=config.max_rows, timeout_s=config.query_timeout_s)
            if config.db_path is not None
            else None
        )
        self._repo = RepoReader(config.repo_root, max_file_bytes=config.max_file_bytes) if config.repo_root else None

    # ------------------------------------------------------------------ helpers
    def _require_db(self) -> ReadOnlyQueryExecutor:
        if self._executor is None:
            raise ToolError("no database is configured on this server (start it with --db)")
        return self._executor

    def _require_repo(self) -> RepoReader:
        if self._repo is None:
            raise ToolError("no repository is configured on this server (start it with --repo-root)")
        return self._repo

    def enabled_tools(self) -> list[str]:
        names = ["system_diagnostics", "disk_usage"]
        if self._executor is not None:
            names += ["list_tables", "query_database"]
        if self._repo is not None:
            names += ["list_repo_files", "read_repo_file", "search_repo"]
        return names

    # --------------------------------------------------------------- diagnostics
    def system_diagnostics(self) -> SystemDiagnostics:
        """Report host platform, Python version, CPU count, load average and server uptime."""
        try:
            load: list[float] | None = [round(x, 2) for x in os.getloadavg()]
        except (AttributeError, OSError):  # not available on Windows
            load = None
        return SystemDiagnostics(
            platform=platform.platform(terse=True),
            python_version=sys.version.split()[0],
            cpu_count=os.cpu_count() or 1,
            load_average=load,
            process_id=os.getpid(),
            server_uptime_s=round(time.monotonic() - self.config.started_at, 3),
            mcp_sdk_version=_mcp_version(),
        )

    def disk_usage(self) -> DiskUsageReport:
        """Report disk usage for the volumes holding the configured database and repository."""
        targets: list[tuple[str, Path]] = []
        if self.config.db_path is not None:
            targets.append(("database", Path(self.config.db_path).resolve().parent))
        if self.config.repo_root is not None:
            targets.append(("repository", Path(self.config.repo_root).resolve()))
        if not targets:
            targets.append(("working_directory", Path.cwd()))
        entries: list[DiskUsageEntry] = []
        gb = 1024**3
        for label, path in targets:
            try:
                usage = shutil.disk_usage(path)
            except OSError as exc:
                raise ToolError(f"cannot stat {label} volume: {exc.strerror}") from exc
            entries.append(
                DiskUsageEntry(
                    label=label,
                    total_gb=round(usage.total / gb, 2),
                    used_gb=round(usage.used / gb, 2),
                    free_gb=round(usage.free / gb, 2),
                    percent_used=round(100 * usage.used / usage.total, 1) if usage.total else 0.0,
                )
            )
        return DiskUsageReport(entries=entries)

    def health(self) -> HealthReport:
        return HealthReport(
            status="ok",
            database="configured" if self._executor else "not configured",
            repository="configured" if self._repo else "not configured",
            tools=self.enabled_tools(),
        )

    # ------------------------------------------------------------------ database
    def list_tables(self) -> DatabaseSchema:
        """List every table in the analytics database with its columns and row count."""
        return self._require_db().describe()

    def query_database(self, sql: str, params: list[SqlParam] | None = None) -> QueryResult:
        """Run ONE read-only SQLite SELECT statement. Put every literal value in `params` and
        reference it with a `?` placeholder; never inline user-supplied values in `sql`.
        Results are capped at the server's max_rows (see `truncated`)."""
        try:
            return self._require_db().execute(sql, params or [])
        except QueryError as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

    # ---------------------------------------------------------------- repository
    def list_repo_files(self, glob: str = "**/*.py") -> FileList:
        """List files in the repository (relative POSIX paths) matching a glob such as '**/*.py'."""
        try:
            return self._require_repo().list_files(glob)
        except RepoAccessError as exc:
            raise ToolError(str(exc)) from exc

    def read_repo_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> FileSlice:
        """Read a UTF-8 text file from the repository. `path` is relative to the repository
        root; lines are 1-based and inclusive. `numbered` carries line-numbered text."""
        try:
            return self._require_repo().read_file(path, start_line, end_line)
        except RepoAccessError as exc:
            raise ToolError(str(exc)) from exc

    def search_repo(self, pattern: str, glob: str = "**/*.py", regex: bool = False) -> SearchResult:
        """Search repository files for a literal string (or a Python regex when regex=true)."""
        try:
            return self._require_repo().search(pattern, glob, regex=regex)
        except RepoAccessError as exc:
            raise ToolError(str(exc)) from exc


class ToolCallError(RuntimeError):
    """A tool call came back with ``isError: true`` (or could not be made at all)."""


class DirectToolCaller:
    """In-process stand-in for an MCP client: same tool names, same structured results.

    Used by unit tests and by code paths that do not need process isolation.  Results
    are round-tripped through ``model_dump(mode="json")`` so callers see exactly the
    JSON shape they would get from ``structuredContent`` over the wire.
    """

    def __init__(self, suite: ToolSuite) -> None:
        self._suite = suite
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if name not in self._suite.enabled_tools():
            raise ToolCallError(f"Unknown tool: {name}")
        method = getattr(self._suite, name)
        try:
            result: BaseModel = method(**arguments)
        except ToolError as exc:
            raise ToolCallError(str(exc)) from exc
        except TypeError as exc:
            raise ToolCallError(f"invalid arguments for {name}: {exc}") from exc
        return result.model_dump(mode="json")
