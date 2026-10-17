"""The Critic: ground-truth checks first, language-model diagnosis second."""

from __future__ import annotations

import builtins
import logging
import re
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from ..llm import LLMError, StructuredLLM
from .models import (
    AlgorithmProblem,
    CheckReport,
    CodePlan,
    Critique,
    RevisionFeedback,
    Severity,
    TestFailure,
    TestRunReport,
)
from .sandbox import SubprocessSandbox
from .static_checks import DEFAULT_ALLOWED_IMPORTS, analyze_source, find_ruff, run_ruff

logger = logging.getLogger(__name__)

PYTEST_INI = "[pytest]\naddopts = -p no:cacheprovider\njunit_family = xunit2\n"
JUNIT_FILE = "report.xml"
_AUTO = "auto"

CRITIC_SYSTEM = """You are the Critic in a self-reflecting code generation loop.
You receive a Python module, the plan it must satisfy, and machine-generated evidence
(static analysis, lint, pytest failures with tracebacks). Diagnose the single most
likely root cause and give the Coder concrete, ordered revision instructions that
reference line numbers and failing tests. Never invent evidence: base every claim on
the report. The reflection must be one sentence the Coder should remember for all
future attempts."""


def build_plan_example_tests(plan: CodePlan | None) -> str | None:
    """Turn planner examples into a pytest module (imports inside each test for isolation)."""
    if plan is None:
        return None
    lines = ["import json", "", "import pytest", ""]
    count = 0
    for spec in plan.functions:
        for index, example in enumerate(spec.examples):
            name = f"test_plan_{spec.name}_example_{index}"
            body = [
                f"def {name}() -> None:",
                f"    from solution import {spec.name}",
                f"    args = json.loads({example.args_json!r})",
            ]
            if example.raises is not None:
                exc_type = getattr(builtins, example.raises, None)
                if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
                    logger.warning("skipping example %s: %r is not a builtin exception", name, example.raises)
                    continue
                body += [f"    with pytest.raises({example.raises}):", f"        {spec.name}(*args)"]
            else:
                body += [f"    assert {spec.name}(*args) == json.loads({example.expected_json!r})"]
            lines += [*body, "", ""]
            count += 1
    return "\n".join(lines) if count else None


def _failure_kind(message: str) -> str:
    if "DID NOT RAISE" in message:
        return "DidNotRaise"
    if message.startswith("assert "):
        return "AssertionError"  # pytest's rewritten assertion message
    head = message.split(":", 1)[0].strip()
    match = re.fullmatch(r"(?:[\w.]+\.)?(\w+)", head)
    return match.group(1) if match else "Error"


def _clean_message(message: str) -> str:
    lines = [line.strip() for line in message.splitlines() if line.strip() and "Use -v to get" not in line]
    return " | ".join(lines)[:500]


_SOLUTION_FRAME = re.compile(r"^solution\.py:(\d+):")
_TEST_FRAME = re.compile(r"^test_\w+\.py:\d+: in ")


def failing_check(traceback_tail: str) -> str | None:
    """Return the test source line that failed, e.g. the assert with concrete inputs."""
    lines = traceback_tail.splitlines()
    for index, line in enumerate(lines[:-1]):
        if _TEST_FRAME.match(line.strip()):
            return lines[index + 1].strip()
    return None


def locate_in_solution(traceback_tail: str) -> str | None:
    """Return 'solution.py:<line>: <source>' for the deepest frame inside the solution."""
    lines = traceback_tail.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        match = _SOLUTION_FRAME.match(lines[index].strip())
        if match:
            source = lines[index + 1].strip() if index + 1 < len(lines) else ""
            return f"solution.py:{match.group(1)}: {source}"
    return None


def parse_junit(xml_path: Path) -> TestRunReport:
    """Convert pytest's JUnit XML into a typed report."""
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    passed = failed = errors = 0
    failures: list[TestFailure] = []
    for suite in suites:
        for case in suite.iter("testcase"):
            classname = case.get("classname", "")
            name = case.get("name", "")
            if case.find("skipped") is not None:
                continue
            problem = case.find("failure")
            is_error = False
            if problem is None:
                problem = case.find("error")
                is_error = problem is not None
            if problem is None:
                passed += 1
                continue
            if is_error:
                errors += 1
            else:
                failed += 1
            if classname.endswith("test_acceptance"):
                origin = "acceptance"
            elif classname.endswith("test_plan_examples"):
                origin = "plan_example"
            else:
                origin = "collection"
            message = (problem.get("message") or "").strip()
            details = (problem.text or "").strip().splitlines()
            failures.append(
                TestFailure(
                    test_name=name or classname or "collection",
                    origin=origin,
                    kind=_failure_kind(message),
                    message=_clean_message(message),
                    traceback_tail="\n".join(details[-14:]),
                )
            )
    return TestRunReport(executed=True, passed=passed, failed=failed, errors=errors, failures=failures)


FAILURE_ADVICE: dict[str, str] = {
    "IndexError": "Audit every index expression against its loop bounds; the last valid index is len(seq) - 1.",
    "AssertionError": "Trace the algorithm by hand on the failing input and find where actual diverges from expected.",
    "DidNotRaise": "Validate arguments up front and raise the documented exception for invalid input.",
    "TypeError": "Check argument types and arity against the planned signature.",
    "RecursionError": "Add a base case or convert the recursion to iteration.",
    "ImportError": "Define every required function at the top level of solution.py.",
    "NameError": "Define or import every name before use.",
    "ZeroDivisionError": "Guard divisions against empty or zero-sized inputs.",
}


def deterministic_feedback(report: CheckReport) -> RevisionFeedback:
    """Rule-based diagnosis used when no critic LLM is configured or it fails."""
    instructions: list[str] = []
    if not report.syntax_ok:
        finding = report.static_findings[0]
        return RevisionFeedback(
            root_cause=f"{finding.message} (line {finding.line})",
            revision_instructions=[f"Fix the syntax error on line {finding.line}; return the complete module."],
            reflection="Always return a complete, syntactically valid module with no markdown fences.",
        )
    for finding in report.blocking_findings:
        instructions.append(f"[{finding.code}] line {finding.line}: {finding.message} - remove or rewrite this.")
    if report.tests.timed_out:
        instructions.append("Tests exceeded the time limit: look for an unbounded loop or exponential recursion.")

    by_kind: dict[str, list[TestFailure]] = defaultdict(list)
    for failure in report.tests.failures:
        by_kind[failure.kind].append(failure)
    ranked = sorted(by_kind.items(), key=lambda kv: -len(kv[1]))
    root_cause = "checks failed without a specific test failure"
    for position, (kind, items) in enumerate(ranked):
        sample = items[0]
        names = ", ".join(f.test_name for f in items[:3]) + (f" (+{len(items) - 3} more)" if len(items) > 3 else "")
        where = locate_in_solution(sample.traceback_tail)
        if position == 0:
            root_cause = f"{kind} in {len(items)} test(s)" + (f" at {where}" if where else "") + f": {sample.message}"
        advice = FAILURE_ADVICE.get(kind, "Reproduce the failing case by hand and fix the faulty branch.")
        location = f" at {where}" if where else ""
        check = failing_check(sample.traceback_tail)
        check_note = f" Failing check: `{check}`." if check and kind != "IndexError" else ""
        instructions.append(f"{kind} in {names}{location}: {sample.message}.{check_note} {advice}")

    if not instructions:
        instructions.append("Checks did not pass but produced no specific failure; re-read the requirements.")
    dominant = ranked[0][0] if ranked else "a static policy violation"
    lesson = FAILURE_ADVICE.get(dominant, "re-check the requirements before rewriting")
    reflection = f"A previous attempt failed with {dominant}; {lesson[0].lower()}{lesson[1:]}"
    return RevisionFeedback(root_cause=root_cause, revision_instructions=instructions, reflection=reflection)


def numbered(code: str) -> str:
    return "\n".join(f"{i:>4} | {line}" for i, line in enumerate(code.splitlines(), start=1))


class CodeCritic:
    """Runs static checks, lint and tests out-of-process, then writes revision feedback."""

    def __init__(
        self,
        problem: AlgorithmProblem,
        *,
        sandbox: SubprocessSandbox | None = None,
        llm: StructuredLLM | None = None,
        ruff_path: str | None = _AUTO,
        allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
        fail_on_lint: bool = False,
    ) -> None:
        self.problem = problem
        self.sandbox = sandbox or SubprocessSandbox()
        self.llm = llm
        self.ruff_path = find_ruff() if ruff_path == _AUTO else ruff_path
        self.allowed_imports = allowed_imports
        self.fail_on_lint = fail_on_lint

    # ------------------------------------------------------------ checks
    def check(self, code: str, plan: CodePlan | None) -> CheckReport:
        required = list(dict.fromkeys([*self.problem.entrypoints, *(f.name for f in (plan.functions if plan else []))]))
        signatures = {f.name: f.signature for f in plan.functions} if plan else {}
        syntax_ok, findings = analyze_source(
            code, required_functions=required, planned_signatures=signatures, allowed_imports=self.allowed_imports
        )
        backend = "ruff" if self.ruff_path else "ast-only"
        if syntax_ok and self.ruff_path:
            findings += run_ruff(code, ruff_path=self.ruff_path)

        blocking = [f for f in findings if f.severity is Severity.ERROR]
        if not syntax_ok or blocking:
            # Policy violations mean we refuse to execute the code at all.
            return CheckReport(
                syntax_ok=syntax_ok,
                static_findings=findings,
                lint_backend=backend,
                tests=TestRunReport(executed=False),
            )
        return CheckReport(
            syntax_ok=True, static_findings=findings, lint_backend=backend, tests=self._run_tests(code, plan)
        )

    def _run_tests(self, code: str, plan: CodePlan | None) -> TestRunReport:
        with tempfile.TemporaryDirectory(prefix="m07-critic-") as tmp:
            workdir = Path(tmp)
            (workdir / "solution.py").write_text(code, encoding="utf-8")
            (workdir / "test_acceptance.py").write_text(self.problem.acceptance_tests, encoding="utf-8")
            plan_tests = build_plan_example_tests(plan)
            if plan_tests:
                (workdir / "test_plan_examples.py").write_text(plan_tests, encoding="utf-8")
            (workdir / "pytest.ini").write_text(PYTEST_INI, encoding="utf-8")
            result = self.sandbox.run_python(
                workdir, ["-m", "pytest", "-q", "--tb=short", f"--junitxml={JUNIT_FILE}", "."]
            )
            junit = workdir / JUNIT_FILE
            if result.timed_out:
                return TestRunReport(executed=True, timed_out=True, stderr_tail=result.stderr[-2000:])
            if not junit.exists():
                logger.error("pytest produced no JUnit report (exit=%s)", result.returncode)
                return TestRunReport(
                    executed=True,
                    errors=1,
                    failures=[
                        TestFailure(
                            test_name="pytest-run",
                            origin="collection",
                            kind="HarnessError",
                            message=f"pytest exited {result.returncode} without a report",
                            traceback_tail=(result.stdout + result.stderr)[-2000:],
                        )
                    ],
                )
            try:
                report = parse_junit(junit)
            except ET.ParseError as exc:
                logger.error("unparsable JUnit XML: %s", exc)
                return TestRunReport(executed=True, errors=1, stderr_tail=str(exc))
            return report.model_copy(update={"stderr_tail": result.stderr[-2000:]})

    # ------------------------------------------------------------ feedback
    def _llm_feedback(self, code: str, plan: CodePlan | None, report: CheckReport) -> RevisionFeedback:
        assert self.llm is not None
        evidence = report.model_dump_json(indent=2, exclude={"tests": {"stderr_tail"}})
        prompt = "\n\n".join(
            [
                f"## Problem\n{self.problem.statement}",
                f"## Plan\n{plan.model_dump_json(indent=2) if plan else '(no plan)'}",
                f"## Code under review (line-numbered)\n{numbered(code)}",
                f"## Evidence (static analysis, lint, tests)\n{evidence}",
            ]
        )
        return self.llm.generate(role="critic", system=CRITIC_SYSTEM, prompt=prompt, output_model=RevisionFeedback)

    def evaluate(self, code: str, plan: CodePlan | None) -> Critique:
        report = self.check(code, plan)
        lint_blocks = self.fail_on_lint and any(f.source == "ruff" for f in report.static_findings)
        passed = report.tests.all_passed and not report.blocking_findings and not lint_blocks
        if passed:
            return Critique(passed=True, report=report)
        feedback: RevisionFeedback | None = None
        if self.llm is not None:
            try:
                feedback = self._llm_feedback(code, plan, report)
            except LLMError as exc:
                logger.warning("critic LLM failed (%s); using deterministic feedback", exc)
        if feedback is None:
            feedback = deterministic_feedback(report)
        return Critique(passed=False, report=report, feedback=feedback)
