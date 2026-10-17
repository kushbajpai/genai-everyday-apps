"""SoftwareBugTriager: parsing, routing, deadlock handling and the reviewer->patch loop."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from m09_multi_agent_mcp.jsonrpc_client import RawClientToolCaller, RawStdioMCPClient
from m09_multi_agent_mcp.launch import server_command, server_env
from m09_multi_agent_mcp.llm import ScriptedLLM
from m09_multi_agent_mcp.offline import BUGGY_BLOCK, REGRESSION_TEST, triage_patch_drafts, triage_script
from m09_multi_agent_mcp.toolsuite import DirectToolCaller, ToolSuite, ToolSuiteConfig
from m09_multi_agent_mcp.triage import (
    AgentError,
    CodeAnalysisAgent,
    PatchAgent,
    ReviewerAgent,
    SwarmLimits,
    SwarmRole,
    SwarmSupervisor,
    TriageAgent,
    apply_edits,
)
from m09_multi_agent_mcp.triage.agents import changed_line_numbers, sha256_text
from m09_multi_agent_mcp.triage.models import IssueReport, PatchDraft, PatchProposal, StackFrame, TextEdit
from m09_multi_agent_mcp.triage.supervisor import fingerprint
from m09_multi_agent_mcp.triage.traceparse import TracebackNotFoundError, map_to_repo_path, parse_traceback


# ------------------------------------------------------------------ helpers
def make_swarm(llm: ScriptedLLM, repo: Path, *, tools: Any = None, limits: SwarmLimits | None = None, run_tests: bool = True):
    tools = tools or DirectToolCaller(ToolSuite(ToolSuiteConfig(repo_root=repo)))
    agents = [TriageAgent(llm), CodeAnalysisAgent(llm, tools), PatchAgent(llm, tools), ReviewerAgent(tools, repo, run_tests=run_tests)]
    return SwarmSupervisor({a.role: a for a in agents}, limits or SwarmLimits(agent_timeout_s=60))


def draft(new: str, test_code: str = REGRESSION_TEST) -> PatchDraft:
    return PatchDraft(edits=[TextEdit(old=BUGGY_BLOCK, new=new)], test_code=test_code, rationale="r")


GOOD_FIX = (
    "    totals = [order_total(order) for order in orders]\n"
    "    if not totals:\n        return 0.0\n"
    "    return round(sum(totals) / len(totals), 2)"
)


# ------------------------------------------------------------- trace parsing
def test_parse_traceback_extracts_frames_and_exception(issue: IssueReport) -> None:
    parsed = parse_traceback(issue.body)
    assert parsed.exception_type == "ZeroDivisionError"
    assert parsed.exception_message == "division by zero"
    assert [(f.file.split("/")[-1], f.line) for f in parsed.frames] == [
        ("app.py", 1511), ("views.py", 42), ("reports.py", 19), ("pricing.py", 30)
    ]
    assert parsed.frames[-1].code == "return round(sum(totals) / len(totals), 2)"


def test_parse_uses_last_traceback_of_a_chain() -> None:
    text = (
        'Traceback (most recent call last):\n  File "/a/x.py", line 1, in f\n    g()\nKeyError: \'k\'\n\n'
        "During handling of the above exception, another exception occurred:\n\n"
        'Traceback (most recent call last):\n  File "/a/y.py", line 9, in h\n    raise ValueError("bad")\nValueError: bad\n'
    )
    parsed = parse_traceback(text)
    assert parsed.exception_type == "ValueError" and parsed.frames[0].file == "/a/y.py"


def test_parse_rejects_text_without_trace() -> None:
    with pytest.raises(TracebackNotFoundError):
        parse_traceback("it is broken, please fix")


def test_path_mapping_longest_suffix_and_ambiguity() -> None:
    files = ["inventory/pricing.py", "billing/pricing.py", "inventory/reports.py"]
    assert map_to_repo_path("/srv/app/inventory/pricing.py", files) == "inventory/pricing.py"
    assert map_to_repo_path("/elsewhere/pricing.py", files) is None  # ambiguous: refuse to guess
    assert map_to_repo_path("/srv/app/dashboard/views.py", files) is None


def test_triage_without_llm_uses_labels(issue: IssueReport) -> None:
    result = TriageAgent(None).handle(issue)
    assert result.severity == "sev2"  # label p1
    assert result.suspect.function == "average_order_value"


def test_triage_rejects_issue_without_trace(issue: IssueReport) -> None:
    with pytest.raises(AgentError):
        TriageAgent(None).handle(issue.model_copy(update={"body": "500 on dashboard"}))


# ---------------------------------------------------------- edit application
def test_apply_edits_requires_unique_match() -> None:
    assert apply_edits("a\nb\n", [TextEdit(old="b", new="c")]) == "a\nc\n"
    with pytest.raises(AgentError, match="found 0 times"):
        apply_edits("a\n", [TextEdit(old="zzz", new="c")])
    with pytest.raises(AgentError, match="found 2 times"):
        apply_edits("x\nx\n", [TextEdit(old="x", new="y")])


def test_changed_line_numbers() -> None:
    assert changed_line_numbers("a\nb\nc\n", "a\nB\nc\nd\n") == {2, 4}


# ----------------------------------------------------- end-to-end routing
def test_reviewer_rejection_then_revision_is_approved(issue: IssueReport, sample_repo: Path) -> None:
    llm = triage_script()
    outcome = make_swarm(llm, sample_repo).run(issue)

    assert outcome.status == "approved", outcome.reason
    route = [(e.sender.value, e.recipient.value, e.payload.kind) for e in outcome.transcript]
    assert route == [
        ("supervisor", "triage", "issue_report"), ("triage", "supervisor", "triage_result"),
        ("supervisor", "code_analysis", "triage_result"), ("code_analysis", "supervisor", "analysis_result"),
        ("supervisor", "patch", "analysis_result"), ("patch", "supervisor", "patch_proposal"),
        ("supervisor", "reviewer", "patch_proposal"), ("reviewer", "supervisor", "review_verdict"),
        ("supervisor", "patch", "revision_request"), ("patch", "supervisor", "patch_proposal"),
        ("supervisor", "reviewer", "patch_proposal"), ("reviewer", "supervisor", "review_verdict"),
    ]
    first, second = outcome.verdicts
    assert not first.approved and [f.rule for f in first.findings] == ["E501"]
    assert second.approved and (second.tests_before_fix, second.tests_after_fix) == ("failed", "passed")
    assert outcome.revisions == 1 and outcome.hops == 6 and outcome.patch is not None and outcome.patch.revision == 2
    # the reviewer's findings were fed back to the PatchAgent on the revision
    revision_prompt = llm.calls_for("patch")[1].prompt
    assert "[E501]" in revision_prompt and 'previous_attempt revision="1"' in revision_prompt
    # analysis facts are computed, not hallucinated
    analysis = outcome.transcript[3].payload
    assert (analysis.file_path, analysis.line, analysis.function) == ("inventory/pricing.py", 30, "average_order_value")
    assert analysis.test_file_path == "tests/test_pricing.py"
    # the real repository was never modified
    assert "if not totals" not in (sample_repo / "inventory/pricing.py").read_text()


def test_swarm_over_real_mcp_stdio_session(issue: IssueReport, sample_repo: Path) -> None:
    with RawStdioMCPClient(server_command(repo_root=sample_repo), env=server_env()) as mcp:
        mcp.initialize()
        outcome = make_swarm(triage_script(), sample_repo, tools=RawClientToolCaller(mcp)).run(issue)
        called = {f.message["params"]["name"] for f in mcp.frames if f.message.get("method") == "tools/call"}
    assert outcome.status == "approved"
    assert called == {"list_repo_files", "read_repo_file", "search_repo"}


def test_max_revisions_ends_rejected(issue: IssueReport, sample_repo: Path) -> None:
    outcome = make_swarm(triage_script(), sample_repo, limits=SwarmLimits(max_revisions=0)).run(issue)
    assert outcome.status == "rejected" and outcome.hops == 4 and len(outcome.verdicts) == 1


def test_identical_resubmission_is_detected_as_cycle(issue: IssueReport, sample_repo: Path) -> None:
    rev1, _ = triage_patch_drafts()
    llm = triage_script(patch_steps=[rev1, rev1, rev1])
    outcome = make_swarm(llm, sample_repo, run_tests=False).run(issue)
    assert outcome.status == "deadlock"
    assert "cycle detected" in outcome.reason and "patch_proposal" in outcome.reason
    assert len(outcome.verdicts) == 1  # the duplicate never reached the reviewer


def test_hop_budget_exhaustion_is_deadlock(issue: IssueReport, sample_repo: Path) -> None:
    outcome = make_swarm(triage_script(), sample_repo, limits=SwarmLimits(max_hops=3), run_tests=False).run(issue)
    assert outcome.status == "deadlock" and "hop budget" in outcome.reason and outcome.hops == 3


class SlowAgent:
    role = SwarmRole.CODE_ANALYSIS

    def __init__(self) -> None:
        self.release = threading.Event()

    def handle(self, payload: Any) -> Any:
        self.release.wait(2.0)
        raise AgentError("released")


def test_agent_timeout(issue: IssueReport, sample_repo: Path) -> None:
    llm = triage_script()
    tools = DirectToolCaller(ToolSuite(ToolSuiteConfig(repo_root=sample_repo)))
    slow = SlowAgent()
    agents = {
        SwarmRole.TRIAGE: TriageAgent(llm),
        SwarmRole.CODE_ANALYSIS: slow,
        SwarmRole.PATCH: PatchAgent(llm, tools),
        SwarmRole.REVIEWER: ReviewerAgent(tools, sample_repo, run_tests=False),
    }
    try:
        outcome = SwarmSupervisor(agents, SwarmLimits(agent_timeout_s=0.1)).run(issue)
    finally:
        slow.release.set()
    assert outcome.status == "timeout" and "code_analysis exceeded" in outcome.reason


def test_total_budget_timeout(issue: IssueReport, sample_repo: Path) -> None:
    ticks = iter([0.0, 0.0, 100.0, 100.0, 100.0])
    tools = DirectToolCaller(ToolSuite(ToolSuiteConfig(repo_root=sample_repo)))
    llm = triage_script()
    agents = [TriageAgent(llm), CodeAnalysisAgent(llm, tools), PatchAgent(llm, tools), ReviewerAgent(tools, sample_repo, run_tests=False)]
    sup = SwarmSupervisor({a.role: a for a in agents}, SwarmLimits(total_timeout_s=10), clock=lambda: next(ticks))
    outcome = sup.run(issue)
    assert outcome.status == "timeout" and "total budget" in outcome.reason


def test_agent_failure_and_protocol_violation(issue: IssueReport, sample_repo: Path) -> None:
    class Broken:
        role = SwarmRole.TRIAGE

        def handle(self, payload: Any) -> Any:
            raise RuntimeError("kaboom")

    class Liar:
        role = SwarmRole.TRIAGE

        def handle(self, payload: Any) -> Any:
            return payload  # returns an IssueReport instead of a TriageResult

    tools = DirectToolCaller(ToolSuite(ToolSuiteConfig(repo_root=sample_repo)))
    llm = triage_script()
    rest = {
        SwarmRole.CODE_ANALYSIS: CodeAnalysisAgent(llm, tools),
        SwarmRole.PATCH: PatchAgent(llm, tools),
        SwarmRole.REVIEWER: ReviewerAgent(tools, sample_repo, run_tests=False),
    }
    crashed = SwarmSupervisor({SwarmRole.TRIAGE: Broken(), **rest}).run(issue)
    assert crashed.status == "failed" and "kaboom" in crashed.reason
    lied = SwarmSupervisor({SwarmRole.TRIAGE: Liar(), **rest}).run(issue)
    assert lied.status == "failed" and "expected TriageResult" in lied.reason


def test_fingerprint_ignores_revision_number() -> None:
    frame = StackFrame(file="f.py", line=1, function="f")
    a = PatchProposal(
        issue_id="1", revision=1, file_path="f.py", original_sha256="x", edits=[TextEdit(old="a", new="b")],
        new_content="b", test_file_path="t.py", test_code="", new_test_content="", rationale="",
    )
    assert fingerprint(SwarmRole.REVIEWER, a) == fingerprint(SwarmRole.REVIEWER, a.model_copy(update={"revision": 7}))
    assert fingerprint(SwarmRole.REVIEWER, a) != fingerprint(SwarmRole.PATCH, a)
    assert frame.line == 1


# ------------------------------------------------------------ reviewer gates
def proposal_for(repo: Path, new_content: str, test_code: str) -> PatchProposal:
    original = (repo / "inventory/pricing.py").read_text()
    tests = (repo / "tests/test_pricing.py").read_text()
    return PatchProposal(
        issue_id="1234", revision=1, file_path="inventory/pricing.py", original_sha256=sha256_text(original),
        edits=[TextEdit(old=BUGGY_BLOCK, new=GOOD_FIX)], new_content=new_content, test_file_path="tests/test_pricing.py",
        test_code=test_code, new_test_content=tests.rstrip("\n") + "\n\n\n" + test_code, rationale="r",
    )


@pytest.fixture()
def reviewer(sample_repo: Path) -> ReviewerAgent:
    return ReviewerAgent(DirectToolCaller(ToolSuite(ToolSuiteConfig(repo_root=sample_repo))), sample_repo, test_timeout_s=60)


def _fixed(repo: Path) -> str:
    return (repo / "inventory/pricing.py").read_text().replace(BUGGY_BLOCK, GOOD_FIX)


def test_reviewer_approves_good_patch(reviewer: ReviewerAgent, sample_repo: Path) -> None:
    verdict = reviewer.handle(proposal_for(sample_repo, _fixed(sample_repo), REGRESSION_TEST))
    assert verdict.approved, verdict.findings
    assert (verdict.tests_before_fix, verdict.tests_after_fix) == ("failed", "passed")


def test_reviewer_blocks_redefined_existing_test(reviewer: ReviewerAgent, sample_repo: Path) -> None:
    shadow = "def test_average_order_value_two_orders() -> None:\n    assert average_order_value([]) == 0.0\n"
    verdict = reviewer.handle(proposal_for(sample_repo, _fixed(sample_repo), shadow))
    assert not verdict.approved
    assert {f.rule for f in verdict.findings} == {"TST001"}
    assert any("redefines existing test test_average_order_value_two_orders" in f.message for f in verdict.findings)


def test_reviewer_blocks_signature_change(reviewer: ReviewerAgent, sample_repo: Path) -> None:
    changed = _fixed(sample_repo).replace(
        "def average_order_value(orders: Sequence[Order]) -> float:",
        "def average_order_value(orders: Sequence[Order], default: float) -> float:",
    )
    verdict = reviewer.handle(proposal_for(sample_repo, changed, REGRESSION_TEST))
    assert [f.rule for f in verdict.findings] == ["API001"]
    assert verdict.tests_after_fix == "skipped"  # mechanical gates fail fast before running tests


def test_reviewer_requires_red_before_green(reviewer: ReviewerAgent, sample_repo: Path) -> None:
    weak = "def test_average_order_value_single_order() -> None:\n    assert average_order_value([Order('A', 1, 2.0)]) == 2.0\n"
    verdict = reviewer.handle(proposal_for(sample_repo, _fixed(sample_repo), weak))
    assert not verdict.approved
    assert verdict.tests_before_fix == "passed"
    assert any(f.rule == "TST002" and "does not reproduce" in f.message for f in verdict.findings)


def test_reviewer_flags_broken_suite_and_stale_patch(reviewer: ReviewerAgent, sample_repo: Path) -> None:
    broken = _fixed(sample_repo).replace("return 0.0", "return 1.0")
    verdict = reviewer.handle(proposal_for(sample_repo, broken, REGRESSION_TEST))
    assert any(f.rule == "TEST" for f in verdict.findings) and verdict.tests_after_fix == "failed"
    stale = proposal_for(sample_repo, _fixed(sample_repo), REGRESSION_TEST).model_copy(update={"original_sha256": "0" * 64})
    assert any(f.rule == "STALE" for f in reviewer.handle(stale).findings)


def test_patch_agent_retries_unapplicable_edit(issue: IssueReport, sample_repo: Path) -> None:
    bogus = PatchDraft(edits=[TextEdit(old="this text is not in the file", new="x")], test_code=REGRESSION_TEST, rationale="r")
    llm = triage_script(patch_steps=[bogus, draft(GOOD_FIX)])
    outcome = make_swarm(llm, sample_repo).run(issue)
    assert outcome.status == "approved" and outcome.revisions == 0
    assert "<edit_error>" in llm.calls_for("patch")[1].prompt
