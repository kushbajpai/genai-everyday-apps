"""HITL lab workflow: an agent plans a database migration, a human approves, the graph applies it.

```text
 START
   |
   v
 [inspect_schema] -> [plan_migration] <------------------------------+
                          |                                          |
                          v                                          | revise
                    [assess_risk]   static SQL rules  +  LLM risk    | (feedback,
                     |         |    (either says high => high)       |  attempts < max)
                 low |         | high                                |
                     |         v                                     |
                     |   (( interrupt_before ))                      |
                     |   [await_approval] ---------------------------+
                     |     |          | abandon
                     |     | approved |
                     v     v          |
                 [apply_migration]    |
                   | ok     | failed  |
                   v        |         |
                 [verify]   |         |
                   |        v         v
                   +----> [report] <--+
                              |
                             END
```

The target database is SQLite so the lab is self-contained; the pattern is the
same for Postgres (transactional DDL) -- and harder for MySQL, whose DDL
auto-commits (see the theory lesson).
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from .checkpoint import Checkpoint, Checkpointer, RunStatus, SqliteCheckpointer
from .errors import GraphError, RunNotResumableError
from .graph import END, CompiledGraph, NodeInterrupt, RetryPolicy, RunContext, RunResult, StateGraph
from .llm import LLMError, StructuredLLM
from .state import add_int, append_list

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

APPROVAL_GATE = "await_approval"
MAX_PLAN_ATTEMPTS = 3


# --------------------------------------------------------------------------- #
# Structured LLM outputs
# --------------------------------------------------------------------------- #


class MigrationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    migration_id: str = Field(pattern=r"^[0-9]{4}_[a-z0-9_]+$", description="e.g. 0002_add_loyalty_tier")
    title: str
    statements: list[str] = Field(min_length=1, description="SQLite statements, one per item, no trailing ';'")
    rollback: list[str] = Field(description="Statements that undo the migration, or comments if impossible")
    rationale: str


class RiskAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: Literal["low", "high"]
    reasons: list[str]


class MigrationState(TypedDict, total=False):
    request: str
    db_path: str
    schema_ddl: str
    plan: dict[str, Any]
    static_findings: list[str]
    risk: dict[str, Any]
    review: dict[str, Any] | None
    feedback: Annotated[list[str], append_list]
    plan_attempts: Annotated[int, add_int]
    result: dict[str, Any]
    report: str
    audit_log: Annotated[list[dict[str, Any]], append_list]


# --------------------------------------------------------------------------- #
# Deterministic SQL risk rules -- the LLM is advisory, these are not.
# --------------------------------------------------------------------------- #

_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bDROP\s+(TABLE|INDEX|VIEW|TRIGGER|COLUMN)\b", re.I), "destructive DROP"),
    (re.compile(r"\bALTER\s+TABLE\s+\w+\s+DROP\b", re.I), "destructive DROP COLUMN"),
    (re.compile(r"\bTRUNCATE\b", re.I), "TRUNCATE removes all rows"),
    (re.compile(r"\bRENAME\b", re.I), "RENAME breaks code that still uses the old name"),
    (re.compile(r"^\s*DELETE\s+FROM\s+\w+\s*$", re.I), "DELETE without WHERE"),
    (re.compile(r"^\s*UPDATE\s+\w+\s+SET\s+(?:(?!\bWHERE\b).)*$", re.I | re.S), "UPDATE without WHERE"),
    (re.compile(r"\bPRAGMA\b|\bATTACH\b", re.I), "connection-level side effects"),
)


def analyze_sql(statements: list[str]) -> list[str]:
    """Return one finding per (statement, rule) match. Empty list == no high-risk pattern."""
    findings: list[str] = []
    for i, stmt in enumerate(statements, start=1):
        for pattern, label in _RULES:
            if pattern.search(stmt):
                findings.append(f"stmt {i}: {label}")
    return findings


# --------------------------------------------------------------------------- #
# Planner / risk classifier (LLM behind the StructuredLLM protocol)
# --------------------------------------------------------------------------- #

PLANNER_SYSTEM = """You are a senior database engineer. Write a SQLite migration for the request.
Return statements in execution order, no trailing semicolons, no BEGIN/COMMIT (the runner wraps a transaction).
Prefer additive, backwards-compatible changes. If reviewer feedback is present, you MUST address every point."""

RISK_SYSTEM = """You review database migrations before they run in production.
level = "high" if any statement can lose data, lock large tables, or break running application code; else "low".
Give short concrete reasons."""


class MigrationPlanner:
    def __init__(self, llm: StructuredLLM) -> None:
        self._llm = llm

    def plan(self, *, request: str, schema_ddl: str, feedback: list[str]) -> MigrationPlan:
        fb = "\n".join(f"- {f}" for f in feedback) or "(none)"
        return self._llm.parse(
            system=PLANNER_SYSTEM,
            user=f"<request>{request}</request>\n<schema>\n{schema_ddl}\n</schema>\n<reviewer_feedback>\n{fb}\n</reviewer_feedback>",
            schema=MigrationPlan,
            max_tokens=2048,
        )

    def assess(self, plan: MigrationPlan, findings: list[str]) -> RiskAssessment:
        stmts = "\n".join(plan.statements)
        return self._llm.parse(
            system=RISK_SYSTEM,
            user=f"<statements>\n{stmts}\n</statements>\n<static_findings>{findings}</static_findings>",
            schema=RiskAssessment,
            max_tokens=512,
        )


class OfflineMigrationLLM:
    """Deterministic stand-in for Claude in the lab's offline mode.

    It knows two canned requests (a loyalty-tier migration and an index) and
    reacts to reviewer feedback asking to keep ``legacy_points``. Its risk
    assessment intentionally *misses* the RENAME risk in the revised plan so the
    lab can show the deterministic rules overriding the model.
    """

    def parse(self, *, system: str, user: str, schema: type[T], max_tokens: int = 1024) -> T:  # noqa: ARG002
        if schema is MigrationPlan:
            return self._plan(user)  # type: ignore[return-value]
        if schema is RiskAssessment:
            return self._risk(user)  # type: ignore[return-value]
        raise LLMError(f"OfflineMigrationLLM cannot produce {schema.__name__}")

    @staticmethod
    def _plan(user: str) -> MigrationPlan:
        request = re.search(r"<request>(.*?)</request>", user, re.S)
        text = (request.group(1) if request else "").lower()
        fb_match = re.search(r"<reviewer_feedback>(.*?)</reviewer_feedback>", user, re.S)
        feedback = (fb_match.group(1) if fb_match else "").lower()
        if "loyalty" in text:
            keep_legacy = "(none)" not in feedback and ("keep" in feedback or "archive" in feedback)
            last = (
                "ALTER TABLE legacy_points RENAME TO legacy_points_archive"
                if keep_legacy
                else "DROP TABLE legacy_points"
            )
            return MigrationPlan(
                migration_id="0002_loyalty_tier_v2" if keep_legacy else "0002_loyalty_tier",
                title="Add customers.loyalty_tier and retire legacy_points",
                statements=[
                    "ALTER TABLE customers ADD COLUMN loyalty_tier TEXT NOT NULL DEFAULT 'standard'",
                    "UPDATE customers SET loyalty_tier = 'gold' WHERE lifetime_value_cents >= 100000",
                    last,
                ],
                rollback=[
                    "ALTER TABLE customers DROP COLUMN loyalty_tier",
                    "ALTER TABLE legacy_points_archive RENAME TO legacy_points"
                    if keep_legacy
                    else "-- legacy_points cannot be restored without a backup",
                ],
                rationale="Additive column with a default is backwards compatible; "
                + ("legacy data is archived, not deleted." if keep_legacy else "legacy_points is unused since v3."),
            )
        if "index" in text and "email" in text:
            return MigrationPlan(
                migration_id="0003_customers_email_index",
                title="Index customers.email",
                statements=["CREATE INDEX IF NOT EXISTS ix_customers_email ON customers (email)"],
                rollback=["DROP INDEX IF EXISTS ix_customers_email"],
                rationale="Login lookups scan the customers table.",
            )
        raise LLMError("offline planner has no canned plan for this request (run with --live and an API key)")

    @staticmethod
    def _risk(user: str) -> RiskAssessment:
        upper = user.upper()
        if "DROP TABLE" in upper:
            return RiskAssessment(level="high", reasons=["DROP TABLE legacy_points permanently deletes data"])
        return RiskAssessment(level="low", reasons=["changes are additive"])


# --------------------------------------------------------------------------- #
# Target database helpers
# --------------------------------------------------------------------------- #

_TARGET_DDL = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    lifetime_value_cents INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS legacy_points (customer_id INTEGER NOT NULL REFERENCES customers (id), points INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS schema_migrations (
    migration_id TEXT PRIMARY KEY,
    statements_sha256 TEXT NOT NULL,
    applied_at TEXT NOT NULL,
    applied_by_run TEXT NOT NULL
);
"""


def init_target_db(path: str | Path) -> None:
    """Create (or reset) the lab's target database with demo rows."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        p.unlink()
    with sqlite3.connect(p) as conn:
        conn.executescript(_TARGET_DDL)
        conn.executemany(
            "INSERT INTO customers (id, email, name, lifetime_value_cents) VALUES (?, ?, ?, ?)",
            [
                (1, "ada@example.com", "Ada", 250_000),
                (2, "grace@example.com", "Grace", 40_000),
                (3, "linus@example.com", "Linus", 120_000),
                (4, "barbara@example.com", "Barbara", 9_000),
            ],
        )
        conn.executemany("INSERT INTO legacy_points VALUES (?, ?)", [(1, 900), (3, 120)])
    conn.close()


def read_schema(path: str | Path) -> str:
    if not Path(path).exists():
        raise FileNotFoundError(f"target database {path} does not exist (run init-db first)")
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    finally:
        conn.close()
    return ";\n".join(r[0] for r in rows) + ";"


def _sha(statements: list[str]) -> str:
    return hashlib.sha256("\n".join(statements).encode()).hexdigest()


def apply_statements(db_path: str, plan: MigrationPlan, *, run_id: str) -> dict[str, Any]:
    """Apply a plan atomically and idempotently (keyed by ``migration_id``)."""
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=30)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT statements_sha256, applied_by_run FROM schema_migrations WHERE migration_id = ?",
            (plan.migration_id,),
        ).fetchone()
        if row is not None:
            conn.execute("ROLLBACK")
            if row[0] != _sha(plan.statements):
                return {"status": "failed", "error": f"{plan.migration_id} already applied with DIFFERENT statements"}
            return {"status": "already_applied", "applied_by_run": row[1], "statements_executed": 0}
        rows_before = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        for stmt in plan.statements:
            conn.execute(stmt)
        conn.execute(
            "INSERT INTO schema_migrations (migration_id, statements_sha256, applied_at, applied_by_run) VALUES (?, ?, ?, ?)",
            (plan.migration_id, _sha(plan.statements), datetime.now(UTC).isoformat(timespec="seconds"), run_id),
        )
        conn.execute("COMMIT")
        return {"status": "applied", "statements_executed": len(plan.statements), "customers_before": rows_before}
    except sqlite3.Error as exc:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        logger.error("migration %s failed and was rolled back: %s", plan.migration_id, exc)
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #


def _audit(node: str, event: str, **data: Any) -> dict[str, Any]:
    return {"node": node, "event": event, **data}


def build_migration_graph(
    planner: MigrationPlanner,
    *,
    checkpointer: Checkpointer,
    max_plan_attempts: int = MAX_PLAN_ATTEMPTS,
) -> CompiledGraph:
    def inspect_schema(state: MigrationState) -> dict[str, Any]:
        ddl = read_schema(state["db_path"])
        return {"schema_ddl": ddl, "audit_log": _audit("inspect_schema", "read", tables=ddl.count("CREATE TABLE"))}

    def plan_migration(state: MigrationState) -> dict[str, Any]:
        plan = planner.plan(request=state["request"], schema_ddl=state["schema_ddl"], feedback=state.get("feedback", []))
        return {
            "plan": plan.model_dump(mode="json"),
            "plan_attempts": 1,
            "review": None,  # a new plan invalidates any previous review
            "audit_log": _audit("plan_migration", "planned", migration_id=plan.migration_id),
        }

    def assess_risk(state: MigrationState) -> dict[str, Any]:
        plan = MigrationPlan.model_validate(state["plan"])
        findings = analyze_sql(plan.statements)
        try:
            llm_risk = planner.assess(plan, findings)
        except LLMError as exc:  # fail closed: no assessment == high risk
            llm_risk = RiskAssessment(level="high", reasons=[f"risk model unavailable: {exc}"])
        level = "high" if findings or llm_risk.level == "high" else "low"
        return {
            "static_findings": findings,
            "risk": {"level": level, "llm_level": llm_risk.level, "reasons": llm_risk.reasons},
            "audit_log": _audit("assess_risk", level, static=len(findings), llm=llm_risk.level),
        }

    def route_after_risk(state: MigrationState) -> str:
        return "needs_approval" if state["risk"]["level"] == "high" else "auto_apply"

    def await_approval(state: MigrationState) -> dict[str, Any]:
        review = state.get("review")
        if not review:
            raise NodeInterrupt("resumed without a review decision", {"needs": "review"})
        event = "approved" if review["approved"] else "rejected"
        update: dict[str, Any] = {"audit_log": _audit(APPROVAL_GATE, event, reviewer=review["reviewer"])}
        if not review["approved"] and review.get("feedback"):
            update["feedback"] = [review["feedback"]]
        return update

    def route_after_approval(state: MigrationState) -> str:
        review = state["review"] or {}
        if review.get("approved"):
            return "approved"
        if review.get("feedback") and state.get("plan_attempts", 0) < max_plan_attempts:
            return "revise"
        return "abandon"

    def apply_migration(state: MigrationState, ctx: RunContext) -> dict[str, Any]:
        plan = MigrationPlan.model_validate(state["plan"])
        result = apply_statements(state["db_path"], plan, run_id=ctx.thread_id)
        return {"result": result, "audit_log": _audit("apply_migration", result["status"])}

    def route_after_apply(state: MigrationState) -> str:
        return "verify" if state["result"]["status"] in ("applied", "already_applied") else "report"

    def verify(state: MigrationState) -> dict[str, Any]:
        conn = sqlite3.connect(state["db_path"])
        try:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        finally:
            conn.close()
        before = state["result"].get("customers_before", customers)
        ok = integrity == "ok" and not fk_violations and customers == before
        checks = {"integrity": integrity, "fk_violations": len(fk_violations), "customers": customers, "ok": ok}
        return {"result": {**state["result"], "verification": checks}, "audit_log": _audit("verify", "ok" if ok else "failed")}

    def report(state: MigrationState) -> dict[str, Any]:
        plan = state.get("plan", {})
        result = state.get("result")
        if result is None:
            outcome = "ABANDONED (rejected by reviewer)"
        elif result["status"] == "failed":
            outcome = f"FAILED and rolled back: {result['error']}"
        elif not result.get("verification", {}).get("ok", False):
            outcome = "APPLIED but verification FAILED -- page the on-call DBA"
        else:
            outcome = f"{result['status'].upper()} and verified"
        text = f"{plan.get('migration_id', '?')}: {outcome}"
        return {"report": text, "audit_log": _audit("report", "done")}

    g = StateGraph(MigrationState)
    llm_retry = RetryPolicy(max_attempts=3, initial_backoff_s=0.5)
    g.add_node("inspect_schema", inspect_schema)
    g.add_node("plan_migration", plan_migration, retry=llm_retry)
    g.add_node("assess_risk", assess_risk, retry=llm_retry)
    g.add_node(APPROVAL_GATE, await_approval)
    g.add_node("apply_migration", apply_migration)
    g.add_node("verify", verify)
    g.add_node("report", report)
    g.set_entry_point("inspect_schema")
    g.add_edge("inspect_schema", "plan_migration")
    g.add_edge("plan_migration", "assess_risk")
    g.add_conditional_edges(
        "assess_risk", route_after_risk, {"auto_apply": "apply_migration", "needs_approval": APPROVAL_GATE}
    )
    g.add_conditional_edges(
        APPROVAL_GATE,
        route_after_approval,
        {"approved": "apply_migration", "revise": "plan_migration", "abandon": "report"},
    )
    g.add_conditional_edges("apply_migration", route_after_apply, {"verify": "verify", "report": "report"})
    g.add_edge("verify", "report")
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer, interrupt_before=[APPROVAL_GATE], max_steps=30)


class NotAwaitingReviewError(GraphError):
    pass


class MigrationWorkflow:
    """Facade used by the lab CLI. Every method is safe to call from a fresh process."""

    def __init__(self, *, planner: MigrationPlanner, checkpointer: Checkpointer) -> None:
        self.checkpointer = checkpointer
        self.graph = build_migration_graph(planner, checkpointer=checkpointer)

    @classmethod
    def offline(cls, checkpoint_db: str | Path) -> MigrationWorkflow:
        return cls(planner=MigrationPlanner(OfflineMigrationLLM()), checkpointer=SqliteCheckpointer(checkpoint_db))

    def plan(self, *, request: str, db_path: str, run_id: str | None = None) -> RunResult:
        return self.graph.invoke(
            {"request": request, "db_path": db_path, "audit_log": _audit("cli", "requested")}, thread_id=run_id
        )

    def approve(self, run_id: str, *, reviewer: str) -> RunResult:
        return self._review(run_id, {"approved": True, "reviewer": reviewer, "feedback": None})

    def reject(self, run_id: str, *, reviewer: str, feedback: str | None = None) -> RunResult:
        return self._review(run_id, {"approved": False, "reviewer": reviewer, "feedback": feedback})

    def status(self, run_id: str) -> Checkpoint:
        return self.graph.get_state(run_id)

    def history(self, run_id: str) -> list[Checkpoint]:
        return self.graph.get_history(run_id)

    def _review(self, run_id: str, review: dict[str, Any]) -> RunResult:
        if not str(review.get("reviewer") or "").strip():
            raise ValueError("reviewer is required")
        head = self.graph.get_state(run_id)
        if head.status is RunStatus.COMPLETED:
            raise RunNotResumableError(f"run {run_id!r} already completed")
        if head.status is not RunStatus.INTERRUPTED or head.next_node != APPROVAL_GATE:
            raise NotAwaitingReviewError(f"run {run_id!r} is {head.status.value} at {head.next_node!r}")
        review["decided_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        return self.graph.resume(run_id, update={"review": review})

