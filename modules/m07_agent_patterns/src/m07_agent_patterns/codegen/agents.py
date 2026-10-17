"""Planner and Coder roles for the self-reflecting code generator."""

from __future__ import annotations

import logging
import re
import textwrap
from collections.abc import Sequence

from ..llm import LLMOutputError, StructuredLLM
from .critic import numbered
from .models import AlgorithmProblem, CodeDraft, CodePlan, Critique

logger = logging.getLogger(__name__)

PLANNER_SYSTEM = """You are the Planner in a Planner -> Coder -> Critic loop.
Decompose the problem into the top-level Python functions that must exist, with exact
typed signatures, concrete requirements, edge cases, and 2-4 I/O examples per public
function (args as a JSON array, expected value as JSON, or an exception name in
`raises`). Choose an algorithm and state its time/space complexity. Do not write code."""

CODER_SYSTEM = """You are the Coder in a Planner -> Coder -> Critic loop.
Return the COMPLETE contents of solution.py: Python 3.13, standard library only
(collections, heapq, bisect, itertools, functools, math, typing, ...), full type hints,
docstrings, no I/O, no top-level side effects, no markdown fences. When critic feedback
is provided, address every instruction explicitly and list what you changed in
`addressed_feedback`. Lessons from earlier attempts are binding."""

_FENCE = re.compile(r"^```(?:python|py)?\s*\n(.*?)\n```\s*$", re.DOTALL)


class PlanningError(RuntimeError):
    """The planner could not produce a plan that covers the problem's entrypoints."""


def strip_markdown_fences(code: str) -> str:
    """Models occasionally wrap code in ```python fences despite instructions."""
    match = _FENCE.match(code.strip())
    return match.group(1) if match else code


class PlannerAgent:
    def __init__(self, llm: StructuredLLM, *, max_attempts: int = 2) -> None:
        self.llm = llm
        self.max_attempts = max_attempts

    def plan(self, problem: AlgorithmProblem) -> CodePlan:
        correction = ""
        for attempt in range(1, self.max_attempts + 1):
            prompt = "\n\n".join(
                [
                    f"## Problem `{problem.name}`\n{problem.statement}",
                    "## Required entrypoints (must appear in the plan with these exact names)\n"
                    + ", ".join(problem.entrypoints),
                    *([correction] if correction else []),
                ]
            )
            plan = self.llm.generate(role="planner", system=PLANNER_SYSTEM, prompt=prompt, output_model=CodePlan)
            missing = set(problem.entrypoints) - {f.name for f in plan.functions}
            if not missing:
                logger.info("plan accepted on attempt %d: %s", attempt, [f.name for f in plan.functions])
                return plan
            logger.warning("plan attempt %d missing entrypoints %s", attempt, sorted(missing))
            correction = f"## Correction\nYour previous plan omitted required functions: {sorted(missing)}."
        raise PlanningError(f"planner omitted entrypoints after {self.max_attempts} attempts")


class CoderAgent:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    def build_prompt(
        self,
        problem: AlgorithmProblem,
        plan: CodePlan,
        previous_code: str | None,
        critique: Critique | None,
        reflections: Sequence[str],
    ) -> str:
        sections = [
            f"## Problem `{problem.name}`\n{problem.statement}",
            f"## Plan\n{plan.model_dump_json(indent=2)}",
        ]
        if reflections:
            sections.append(
                "## Lessons from earlier attempts (verbal memory)\n" + "\n".join(f"- {r}" for r in reflections)
            )
        if previous_code is not None and critique is not None and critique.feedback is not None:
            failures = "\n".join(
                f"- {f.test_name} [{f.kind}] {f.message}\n{textwrap.indent(f.traceback_tail, '    ')}"
                for f in critique.report.tests.failures[:8]
            )
            static = "\n".join(
                f"- {f.code} line {f.line}: {f.message} ({f.severity})" for f in critique.report.static_findings[:12]
            )
            sections += [
                f"## Your previous solution.py\n{numbered(previous_code)}",
                f"## Critic diagnosis\nRoot cause: {critique.feedback.root_cause}\n"
                + "\n".join(f"{i}. {step}" for i, step in enumerate(critique.feedback.revision_instructions, 1)),
                f"## Raw evidence\nTests: {critique.report.tests.passed} passed, "
                f"{critique.report.tests.failed} failed, {critique.report.tests.errors} errors, "
                f"timed_out={critique.report.tests.timed_out}\n{failures or '- (no test failures)'}\n"
                f"Static findings:\n{static or '- none'}",
            ]
        return "\n\n".join(sections)

    def write(
        self,
        problem: AlgorithmProblem,
        plan: CodePlan,
        *,
        previous_code: str | None = None,
        critique: Critique | None = None,
        reflections: Sequence[str] = (),
    ) -> CodeDraft:
        prompt = self.build_prompt(problem, plan, previous_code, critique, reflections)
        draft = self.llm.generate(role="coder", system=CODER_SYSTEM, prompt=prompt, output_model=CodeDraft)
        code = strip_markdown_fences(draft.module_code)
        if not code.strip():
            raise LLMOutputError("coder returned an empty module")
        if not code.endswith("\n"):
            code += "\n"
        return draft.model_copy(update={"module_code": code})
