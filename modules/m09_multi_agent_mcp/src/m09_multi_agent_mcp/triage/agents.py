"""The four specialist agents of the SoftwareBugTriager swarm.

Division of labour between code and model, agent by agent:

=================  ======================================  ==================================
agent              deterministic (code)                    judgement (LLM)
=================  ======================================  ==================================
TriageAgent        parse traceback, pick suspect frame      severity + one-line impact summary
CodeAnalysisAgent  map path, read file via MCP, verify line root-cause hypothesis
PatchAgent         apply search/replace edits, hash checks  the fix and the regression test
ReviewerAgent      style, API, test contract, red/green run (none - gates are mechanical)
=================  ======================================  ==================================

Agents touch the repository only through a :class:`ToolCaller` - in production, a live
MCP session to the ops server - so they can run on a different machine than the code.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Protocol

from ..llm import StructuredLLM
from ..toolsuite import ToolCallError
from .models import (
    AnalysisResult,
    IssueReport,
    PatchDraft,
    PatchProposal,
    ReviewFinding,
    ReviewVerdict,
    RevisionRequest,
    RootCauseHypothesis,
    StackFrame,
    SwarmRole,
    TextEdit,
    TriageAssessment,
    TriageResult,
)
from .review import api_findings, check_test_contract, run_tests_in_sandbox, style_findings
from .traceparse import TracebackNotFoundError, innermost_repo_frame, is_third_party, parse_traceback

logger = logging.getLogger(__name__)


class AgentError(RuntimeError):
    """An agent could not produce its output (the supervisor turns this into a ``failed`` outcome)."""


class ToolCaller(Protocol):
    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_whole_file(tools: ToolCaller, path: str) -> str:
    return str(tools.call_tool("read_repo_file", {"path": path})["content"])


# --------------------------------------------------------------------- triage
TRIAGE_SYSTEM = (
    "You triage production incidents. Given an issue and its parsed exception, rate severity "
    "(sev1 = outage/data loss, sev2 = major feature broken, sev3 = degraded, sev4 = cosmetic) and "
    "write one sentence describing user-visible impact and trigger."
)

_LABEL_SEVERITY = {"p0": "sev1", "sev1": "sev1", "p1": "sev2", "sev2": "sev2", "p2": "sev3", "sev3": "sev3", "p3": "sev4"}


class TriageAgent:
    role = SwarmRole.TRIAGE

    def __init__(self, llm: StructuredLLM | None = None) -> None:
        self._llm = llm

    def handle(self, payload: IssueReport) -> TriageResult:
        try:
            parsed = parse_traceback(payload.body)
        except TracebackNotFoundError as exc:
            raise AgentError(f"issue {payload.issue_id} has no usable stack trace: {exc}") from exc
        in_house = [frame for frame in parsed.frames if not is_third_party(frame)]
        if not in_house:
            raise AgentError("every frame is third-party; escalate to the dependency owner")
        suspect = in_house[-1]
        if self._llm is not None:
            assessment = self._llm.generate(
                agent=self.role.value,
                system=TRIAGE_SYSTEM,
                prompt=(
                    f"<issue title={json.dumps(payload.title)} labels={json.dumps(payload.labels)}>\n{payload.body}\n</issue>\n"
                    f"<parsed>{parsed.exception_type}: {parsed.exception_message} at {suspect.file}:{suspect.line}</parsed>"
                ),
                schema=TriageAssessment,
            )
            severity, summary = assessment.severity, assessment.summary
        else:  # deterministic fallback: labels decide, title summarises
            severity = next((_LABEL_SEVERITY[l.lower()] for l in payload.labels if l.lower() in _LABEL_SEVERITY), "sev3")
            summary = f"{payload.title} ({parsed.exception_type} in {suspect.function})"
        return TriageResult(
            issue_id=payload.issue_id,
            exception_type=parsed.exception_type,
            exception_message=parsed.exception_message,
            frames=parsed.frames,
            suspect=suspect,
            severity=severity,
            summary=summary,
        )


# --------------------------------------------------------------- code analysis
ANALYSIS_SYSTEM = (
    "You are a debugging expert. Using ONLY the code shown, explain in at most two sentences why "
    "the failing line raises the given exception, naming the input condition that triggers it."
)


def enclosing_function(source: str, line: int) -> tuple[str, int, int] | None:
    """(name, start, end) of the innermost function containing ``line``."""
    best: tuple[str, int, int] | None = None
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno is not None:
            if node.lineno <= line <= node.end_lineno and (best is None or node.lineno >= best[1]):
                best = (node.name, node.lineno, node.end_lineno)
    return best


class CodeAnalysisAgent:
    role = SwarmRole.CODE_ANALYSIS

    def __init__(self, llm: StructuredLLM, tools: ToolCaller) -> None:
        self._llm = llm
        self._tools = tools

    def _locate_line(self, lines: list[str], frame: StackFrame) -> tuple[int, float]:
        """Trust the reported line only if its code matches; otherwise re-find it (version skew)."""
        if frame.code is None:
            return frame.line, 0.6
        if 1 <= frame.line <= len(lines) and lines[frame.line - 1].strip() == frame.code:
            return frame.line, 1.0
        hits = [i for i, text in enumerate(lines, start=1) if text.strip() == frame.code]
        if len(hits) == 1:
            logger.warning("line drift: %s reported at %d, found at %d", frame.file, frame.line, hits[0])
            return hits[0], 0.8
        raise AgentError(f"code at {frame.file}:{frame.line} does not match the deployed source; check the release")

    def handle(self, payload: TriageResult) -> AnalysisResult:
        try:
            files = list(self._tools.call_tool("list_repo_files", {"glob": "**/*.py"})["files"])
            located = innermost_repo_frame(payload.frames, files)
            if located is None:
                raise AgentError("no stack frame maps onto a file in this repository")
            frame, path = located
            content = _read_whole_file(self._tools, path)
            lines = content.splitlines()
            line, line_confidence = self._locate_line(lines, frame)
            snippet = str(
                self._tools.call_tool(
                    "read_repo_file", {"path": path, "start_line": max(1, line - 6), "end_line": min(len(lines), line + 3)}
                )["numbered"]
            )
            func = enclosing_function(content, line)
            function_name = func[0] if func else frame.function
            hits = self._tools.call_tool("search_repo", {"pattern": function_name, "glob": "tests/**/*.py"})["matches"]
        except ToolCallError as exc:
            raise AgentError(f"MCP tool call failed during analysis: {exc}") from exc
        related = sorted({str(hit["path"]) for hit in hits})
        module = Path(path).stem
        preferred = f"tests/test_{module}.py"
        test_file = preferred if preferred in files else (related[0] if related else preferred)

        function_source = "\n".join(lines[func[1] - 1 : func[2]]) if func else snippet
        hypothesis = self._llm.generate(
            agent=self.role.value,
            system=ANALYSIS_SYSTEM,
            prompt=(
                f"<exception>{payload.exception_type}: {payload.exception_message}</exception>\n"
                f"<failing_line file={json.dumps(path)} line=\"{line}\">{lines[line - 1].strip()}</failing_line>\n"
                f"<function>\n{function_source}\n</function>"
            ),
            schema=RootCauseHypothesis,
        )
        return AnalysisResult(
            issue_id=payload.issue_id,
            file_path=path,
            line=line,
            function=function_name,
            snippet=snippet,
            file_sha256=sha256_text(content),
            test_file_path=test_file,
            related_tests=related,
            root_cause=hypothesis.root_cause,
            confidence=round(min(hypothesis.confidence, line_confidence), 2),
            exception_type=payload.exception_type,
        )


# ---------------------------------------------------------------------- patch
PATCH_SYSTEM = (
    "You fix bugs with the smallest correct change. Return search/replace edits whose `old` text "
    "appears EXACTLY ONCE in the file, plus pytest test function(s) to append to the test file that "
    "fail before the fix and pass after it. Do not change public function signatures. Do not "
    "rename or redefine existing tests. Follow the style guide exactly."
)


def apply_edits(content: str, edits: list[TextEdit]) -> str:
    """Apply search/replace edits; every ``old`` must match exactly once (no fuzzy matching)."""
    for index, edit in enumerate(edits, start=1):
        count = content.count(edit.old)
        if count != 1:
            raise AgentError(f"edit {index}: `old` text found {count} times (must be exactly once)")
        content = content.replace(edit.old, edit.new, 1)
    return content


class PatchAgent:
    role = SwarmRole.PATCH

    def __init__(self, llm: StructuredLLM, tools: ToolCaller, *, max_edit_attempts: int = 2) -> None:
        self._llm = llm
        self._tools = tools
        self._max_edit_attempts = max_edit_attempts

    def handle(self, payload: AnalysisResult | RevisionRequest) -> PatchProposal:
        if isinstance(payload, RevisionRequest):
            analysis, revision = payload.analysis, payload.previous.revision + 1
            feedback = "\n".join(
                f"- [{f.rule}] {f.path or ''}:{f.line or ''} {f.message}" for f in payload.verdict.findings
            )
            previous = (
                f"\n<previous_attempt revision=\"{payload.previous.revision}\">\n"
                f"{json.dumps([e.model_dump() for e in payload.previous.edits])}\n"
                f"<test_code>\n{payload.previous.test_code}\n</test_code>\n</previous_attempt>\n"
                f"<review_findings>\n{feedback}\n</review_findings>\nAddress EVERY finding."
            )
        else:
            analysis, revision, previous = payload, 1, ""
        try:
            content = _read_whole_file(self._tools, analysis.file_path)
            try:
                test_content = _read_whole_file(self._tools, analysis.test_file_path)
            except ToolCallError:
                test_content = ""  # the test file does not exist yet
            try:
                style_guide = _read_whole_file(self._tools, "STYLE.md")
            except ToolCallError:
                style_guide = "(no style guide)"
        except ToolCallError as exc:
            raise AgentError(f"MCP tool call failed while preparing the patch: {exc}") from exc
        if sha256_text(content) != analysis.file_sha256:
            raise AgentError(f"{analysis.file_path} changed since analysis; re-run triage")

        prompt = (
            f"<style_guide>\n{style_guide}\n</style_guide>\n"
            f"<root_cause>{analysis.root_cause}</root_cause>\n"
            f"<file path={json.dumps(analysis.file_path)} failing_line=\"{analysis.line}\">\n{content}\n</file>\n"
            f"<test_file path={json.dumps(analysis.test_file_path)}>\n{test_content}\n</test_file>{previous}"
        )
        error_note = ""
        for attempt in range(1, self._max_edit_attempts + 1):
            draft = self._llm.generate(agent=self.role.value, system=PATCH_SYSTEM, prompt=prompt + error_note, schema=PatchDraft)
            try:
                new_content = apply_edits(content, draft.edits)
            except AgentError as exc:
                logger.warning("patch attempt %d could not be applied: %s", attempt, exc)
                error_note = f"\n<edit_error>{exc}</edit_error>\nReturn edits whose `old` text matches the file exactly once."
                continue
            if new_content == content:
                error_note = "\n<edit_error>The edits did not change the file.</edit_error>"
                continue
            test_code = draft.test_code.strip("\n") + "\n"
            new_test_content = (test_content.rstrip("\n") + "\n\n\n" + test_code) if test_content.strip() else test_code
            return PatchProposal(
                issue_id=analysis.issue_id,
                revision=revision,
                file_path=analysis.file_path,
                original_sha256=analysis.file_sha256,
                edits=draft.edits,
                new_content=new_content,
                test_file_path=analysis.test_file_path,
                test_code=test_code,
                new_test_content=new_test_content,
                rationale=draft.rationale,
            )
        raise AgentError(f"could not produce an applicable patch in {self._max_edit_attempts} attempts")


# -------------------------------------------------------------------- reviewer
def changed_line_numbers(original: str, updated: str) -> set[int]:
    """1-based line numbers in ``updated`` that are new or modified relative to ``original``."""
    changed: set[int] = set()
    matcher = difflib.SequenceMatcher(a=original.splitlines(), b=updated.splitlines(), autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "insert"}:
            changed.update(range(j1 + 1, j2 + 1))
    return changed


class ReviewerAgent:
    """Mechanical gatekeeper: style on changed lines, API + test contracts, red/green test run."""

    role = SwarmRole.REVIEWER

    def __init__(self, tools: ToolCaller, repo_root: Path | None, *, run_tests: bool = True, test_timeout_s: float = 60.0) -> None:
        if run_tests and repo_root is None:
            raise ValueError("run_tests=True needs a local repo_root to build the sandbox from")
        self._tools = tools
        self._repo_root = repo_root
        self._run_tests = run_tests
        self._test_timeout_s = test_timeout_s

    def handle(self, payload: PatchProposal) -> ReviewVerdict:
        findings: list[ReviewFinding] = []
        try:
            original = _read_whole_file(self._tools, payload.file_path)
            try:
                original_tests = _read_whole_file(self._tools, payload.test_file_path)
            except ToolCallError:
                original_tests = ""
        except ToolCallError as exc:
            raise AgentError(f"reviewer could not read sources over MCP: {exc}") from exc

        if sha256_text(original) != payload.original_sha256:
            findings.append(ReviewFinding(rule="STALE", severity="error", message="patch was written against an older file"))

        is_library = not payload.file_path.startswith("tests/")
        changed = changed_line_numbers(original, payload.new_content)
        findings += [
            f for f in style_findings(payload.file_path, payload.new_content, library_code=is_library)
            if f.line is None or f.line in changed or f.rule == "E999"
        ]
        changed_tests = changed_line_numbers(original_tests, payload.new_test_content)
        findings += [
            f for f in style_findings(payload.test_file_path, payload.new_test_content, library_code=False)
            if f.line is None or f.line in changed_tests or f.rule == "E999"
        ]
        if not any(f.rule == "E999" for f in findings):
            findings += api_findings(payload.file_path, original, payload.new_content)
            findings += check_test_contract(payload.test_file_path, original_tests, payload.test_code, payload.new_test_content)

        before = after = "skipped"
        if self._run_tests and self._repo_root is not None and not any(f.severity == "error" for f in findings):
            red = run_tests_in_sandbox(
                self._repo_root, {payload.test_file_path: payload.new_test_content}, timeout_s=self._test_timeout_s
            )
            green = run_tests_in_sandbox(
                self._repo_root,
                {payload.file_path: payload.new_content, payload.test_file_path: payload.new_test_content},
                timeout_s=self._test_timeout_s,
            )
            before, after = red.outcome, green.outcome
            if red.outcome == "passed":
                findings.append(
                    ReviewFinding(rule="TST002", severity="error", message="new test passes on the unpatched code; it does not reproduce the bug")
                )
            if green.outcome != "passed":
                findings.append(
                    ReviewFinding(rule="TEST", severity="error", message=f"test suite {green.outcome} with the patch: {green.tail}")
                )
        approved = not any(f.severity == "error" for f in findings)
        return ReviewVerdict(
            issue_id=payload.issue_id,
            revision=payload.revision,
            approved=approved,
            findings=findings,
            tests_before_fix=before,
            tests_after_fix=after,
        )
