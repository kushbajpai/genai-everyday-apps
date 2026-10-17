"""Lab 4 - Run the hierarchical analytics team (Supervisor -> DataEngineer / ReportWriter).

    python labs/lab04_analytics_team.py            # offline scripted model
    python labs/lab04_analytics_team.py --live     # real claude-opus-5-5
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path

import _bootstrap
from m09_multi_agent_mcp.llm import AnthropicStructuredLLM, StructuredLLM
from m09_multi_agent_mcp.offline import analytics_script
from m09_multi_agent_mcp.sales_db import ReadOnlyQueryExecutor, seed_database
from m09_multi_agent_mcp.team import SupervisorAgent

REQUEST = "Give the board a one-page view of how 2025 went: where revenue came from and how it trended."


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    llm: StructuredLLM = AnthropicStructuredLLM(effort="medium") if args.live else analytics_script()
    with tempfile.TemporaryDirectory() as tmp:
        executor = ReadOnlyQueryExecutor(seed_database(Path(tmp) / "sales.db"))
        report = SupervisorAgent(llm, executor).run(REQUEST)

    print("== transcript (every hop is a typed Envelope)")
    for env in report.transcript:
        print(f"{env.message_id}  {env.sender.value:>13} -> {env.recipient.value:<13} {env.payload.kind}")
    print("\n== findings")
    for finding in report.findings:
        status = f"error={finding.error}" if finding.error else f"{len(finding.rows)} row(s)"
        print(f"[{finding.task_id}] attempts={finding.attempts} {status} :: {finding.question}")
    print("\n== executive summary")
    print(report.summary.headline)
    for point in report.summary.key_points:
        print(f"  - {point}")
    for risk in report.summary.risks:
        print(f"  ! {risk}")
    print(f"  > {report.summary.recommendation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
