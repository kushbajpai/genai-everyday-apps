"""Lab 5 / assignment benchmark - SoftwareBugTriager swarm over a live MCP stdio session.

    python labs/lab05_bug_triage_swarm.py                 # offline scripted model, real MCP server
    python labs/lab05_bug_triage_swarm.py --live          # real claude-opus-5-5
    python labs/lab05_bug_triage_swarm.py --max-revisions 0   # watch the run end "rejected"
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging

import _bootstrap
from m09_multi_agent_mcp.jsonrpc_client import RawClientToolCaller, RawStdioMCPClient
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.llm import AnthropicStructuredLLM, StructuredLLM
from m09_multi_agent_mcp.offline import triage_script
from m09_multi_agent_mcp.triage import (
    CodeAnalysisAgent,
    IssueReport,
    PatchAgent,
    ReviewerAgent,
    SwarmLimits,
    SwarmSupervisor,
    TriageAgent,
)


def load_issue() -> IssueReport:
    raw = json.loads((_bootstrap.DATA_DIR / "issue_1234.json").read_text())
    return IssueReport(
        issue_id=str(raw["number"]), source=raw["source"], title=raw["title"], body=raw["body"], labels=raw["labels"]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-revisions", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    llm: StructuredLLM = AnthropicStructuredLLM(effort="high") if args.live else triage_script()
    repo = _bootstrap.SAMPLE_REPO

    with RawStdioMCPClient(server_command(repo_root=repo), env=server_env()) as mcp:
        info = mcp.initialize()
        print(f"MCP session: {info.server_name} {info.server_version} via stdio ({info.protocol_version})")
        tools = RawClientToolCaller(mcp)
        agents = [
            TriageAgent(llm),
            CodeAnalysisAgent(llm, tools),
            PatchAgent(llm, tools),
            ReviewerAgent(tools, repo, run_tests=True),
        ]
        supervisor = SwarmSupervisor({a.role: a for a in agents}, SwarmLimits(max_revisions=args.max_revisions))
        outcome = supervisor.run(load_issue())
        tool_calls = [f.message["params"]["name"] for f in mcp.frames if f.message.get("method") == "tools/call"]

    print(f"MCP tools/call frames: {len(tool_calls)} ({', '.join(sorted(set(tool_calls)))})\n")
    print("== routing transcript")
    for env in outcome.transcript:
        payload = env.payload
        note = ""
        if payload.kind == "triage_result":
            note = f"{payload.exception_type} at {payload.suspect.file}:{payload.suspect.line} [{payload.severity}]"
        elif payload.kind == "analysis_result":
            note = f"{payload.file_path}:{payload.line} in {payload.function}() confidence={payload.confidence}"
        elif payload.kind == "patch_proposal":
            note = f"revision {payload.revision}, {len(payload.edits)} edit(s), test -> {payload.test_file_path}"
        elif payload.kind == "review_verdict":
            rules = ", ".join(f"{f.rule}@{f.path}:{f.line}" for f in payload.findings) or "no findings"
            note = f"approved={payload.approved} ({rules}) tests red={payload.tests_before_fix} green={payload.tests_after_fix}"
        print(f"{env.message_id}  {env.sender.value:>13} -> {env.recipient.value:<13} {payload.kind:<17} {note}".rstrip())

    print(f"\nOUTCOME: {outcome.status} - {outcome.reason} (hops={outcome.hops}, revisions={outcome.revisions})")
    if outcome.status == "approved" and outcome.patch is not None:
        original = (repo / outcome.patch.file_path).read_text()
        diff = difflib.unified_diff(
            original.splitlines(keepends=True),
            outcome.patch.new_content.splitlines(keepends=True),
            fromfile=f"a/{outcome.patch.file_path}",
            tofile=f"b/{outcome.patch.file_path}",
        )
        print("\n" + "".join(diff))
        print(f"+ appended to {outcome.patch.test_file_path}:\n{outcome.patch.test_code}")
    return 0 if outcome.status == "approved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
