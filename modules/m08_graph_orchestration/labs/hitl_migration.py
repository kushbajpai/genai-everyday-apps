"""Lab 8 -- Human-in-the-loop database migration, one CLI invocation per step.

Every sub-command builds a fresh engine from the SQLite checkpoint file, so
`plan` and `approve` really run in different processes.

    python labs/hitl_migration.py init-db
    python labs/hitl_migration.py plan --run-id mig-001 "Add a loyalty_tier column ... drop legacy_points"
    python labs/hitl_migration.py status mig-001
    python labs/hitl_migration.py approve mig-001 --reviewer dba-alice
    python labs/hitl_migration.py reject mig-001 --reviewer dba-alice --feedback "keep the data"
    python labs/hitl_migration.py history mig-001
    python labs/hitl_migration.py replay mig-001 mig-001:0007

Offline by default (deterministic fake LLM). Pass --live to plan with Claude
(requires ANTHROPIC_API_KEY). Data lives in $M08_LAB_DIR (default: <tmp>/m08_lab).
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m08_graph_orchestration import GraphError, RunResult, RunStatus, SqliteCheckpointer  # noqa: E402
from m08_graph_orchestration.llm import AnthropicStructuredLLM, LLMError  # noqa: E402
from m08_graph_orchestration.migration import (  # noqa: E402
    MigrationPlanner,
    MigrationWorkflow,
    OfflineMigrationLLM,
    init_target_db,
)

DATA_DIR = Path(os.environ.get("M08_LAB_DIR", Path(tempfile.gettempdir()) / "m08_lab"))
TARGET_DB = DATA_DIR / "shop.db"
CHECKPOINT_DB = DATA_DIR / "migration_checkpoints.db"


def build_workflow(live: bool) -> MigrationWorkflow:
    llm = AnthropicStructuredLLM(effort="medium") if live else OfflineMigrationLLM()
    return MigrationWorkflow(planner=MigrationPlanner(llm), checkpointer=SqliteCheckpointer(CHECKPOINT_DB))


def print_result(result: RunResult) -> None:
    v = result.values
    print(f"run_id:      {result.thread_id}")
    print(f"status:      {result.status.value}")
    if plan := v.get("plan"):
        print(f"migration:   {plan['migration_id']}  (plan attempt {v.get('plan_attempts', 1)})")
        for i, stmt in enumerate(plan["statements"], start=1):
            print(f"  {i}. {stmt}")
    if risk := v.get("risk"):
        print(f"risk:        {risk['level']} (llm={risk['llm_level']}, static findings={len(v.get('static_findings', []))})")
        for finding in v.get("static_findings", []):
            print(f"  ! {finding}")
    if result.status is RunStatus.INTERRUPTED:
        print(f"halted at:   {result.next_node} -- checkpoint {result.checkpoint_id} saved")
        print(f"next:        approve {result.thread_id} --reviewer <you>")
        print(f"         or  reject {result.thread_id} --reviewer <you> [--feedback '...']")
    if result.error:
        print(f"error:       {result.error}")
        print(f"next:        fix the cause, then: resume {result.thread_id}  (re-runs {result.next_node!r})")
    if report := v.get("report"):
        print(f"report:      {report}")


def cmd_init_db(_: argparse.Namespace) -> int:
    init_target_db(TARGET_DB)
    if CHECKPOINT_DB.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(f"{CHECKPOINT_DB}{suffix}").unlink(missing_ok=True)
    print(f"target db:   {TARGET_DB} (4 customers, legacy_points table)")
    print(f"checkpoints: {CHECKPOINT_DB} (reset)")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    print_result(build_workflow(args.live).plan(request=args.request, db_path=str(TARGET_DB), run_id=args.run_id))
    return 0


def cmd_approve(args: argparse.Namespace) -> int:
    print_result(build_workflow(args.live).approve(args.run_id, reviewer=args.reviewer))
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    print_result(build_workflow(args.live).reject(args.run_id, reviewer=args.reviewer, feedback=args.feedback))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    print_result(RunResult.from_checkpoint(build_workflow(False).status(args.run_id)))
    return 0


def cmd_history(args: argparse.Namespace) -> int:
    print(f"{'checkpoint':<14} {'source':<10} {'node':<16} {'next':<16} status")
    for cp in reversed(build_workflow(False).history(args.run_id)):
        print(f"{cp.checkpoint_id:<14} {cp.source.value:<10} {cp.node or '-':<16} {cp.next_node or '-':<16} {cp.status.value}")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    print_result(build_workflow(args.live).graph.resume(args.run_id))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    print_result(build_workflow(args.live).graph.replay(args.run_id, args.checkpoint_id))
    return 0


def cmd_schema(_: argparse.Namespace) -> int:
    with sqlite3.connect(TARGET_DB) as conn:
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({name})")]
            print(f"{name}: {', '.join(cols)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="use Claude instead of the offline fake")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db").set_defaults(fn=cmd_init_db)
    p = sub.add_parser("plan")
    p.add_argument("request")
    p.add_argument("--run-id", default=None)
    p.set_defaults(fn=cmd_plan)
    a = sub.add_parser("approve")
    a.add_argument("run_id")
    a.add_argument("--reviewer", required=True)
    a.set_defaults(fn=cmd_approve)
    r = sub.add_parser("reject")
    r.add_argument("run_id")
    r.add_argument("--reviewer", required=True)
    r.add_argument("--feedback", default=None)
    r.set_defaults(fn=cmd_reject)
    for name, fn in (("status", cmd_status), ("history", cmd_history)):
        s = sub.add_parser(name)
        s.add_argument("run_id")
        s.set_defaults(fn=fn)
    rs = sub.add_parser("resume", help="retry a failed run from its failed node")
    rs.add_argument("run_id")
    rs.set_defaults(fn=cmd_resume)
    rp = sub.add_parser("replay", help="time travel: fork from a checkpoint and re-execute")
    rp.add_argument("run_id")
    rp.add_argument("checkpoint_id")
    rp.set_defaults(fn=cmd_replay)
    sub.add_parser("schema").set_defaults(fn=cmd_schema)

    args = parser.parse_args(argv)
    # The CLI prints errors itself; -v shows engine logs (including tracebacks of failed nodes).
    logging.basicConfig(level=logging.INFO if args.verbose else logging.CRITICAL, format="%(levelname)s %(name)s: %(message)s")
    try:
        return int(args.fn(args))
    except (GraphError, LLMError, ValueError, FileNotFoundError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
