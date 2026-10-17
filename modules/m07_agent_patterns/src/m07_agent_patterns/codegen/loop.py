"""The Planner -> Coder -> Critic reflection loop (Reflexion for code)."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable

from ..llm import LLMError, StructuredLLM
from .agents import CoderAgent, PlannerAgent, PlanningError
from .critic import CodeCritic
from .models import (
    AlgorithmProblem,
    CodePlan,
    Critique,
    IterationRecord,
    ReflectionResult,
    RevisionFeedback,
    StopReason,
)

logger = logging.getLogger(__name__)

IterationHook = Callable[[IterationRecord], None]
PlanHook = Callable[[CodePlan], None]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReflectionLoop:
    """Bounded generate -> verify -> reflect cycle.

    Termination is guaranteed by three independent brakes:
    ``max_iterations`` (hard budget), stagnation detection (identical code
    resubmitted ``stagnation_limit`` times), and LLM failure (no retries
    here - the transport layer already retried).
    """

    def __init__(
        self,
        planner: PlannerAgent,
        coder: CoderAgent,
        critic: CodeCritic,
        *,
        max_iterations: int = 4,
        memory_window: int = 3,
        stagnation_limit: int = 2,
        on_iteration: IterationHook | None = None,
        on_plan: PlanHook | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if memory_window < 0 or stagnation_limit < 1:
            raise ValueError("memory_window must be >= 0 and stagnation_limit >= 1")
        self.planner = planner
        self.coder = coder
        self.critic = critic
        self.max_iterations = max_iterations
        self.memory_window = memory_window
        self.stagnation_limit = stagnation_limit
        self.on_iteration = on_iteration
        self.on_plan = on_plan

    def run(self, problem: AlgorithmProblem) -> ReflectionResult:
        try:
            plan = self.planner.plan(problem)
        except (LLMError, PlanningError) as exc:
            logger.error("planning failed: %s", exc)
            return ReflectionResult(
                problem=problem.name,
                plan=None,
                stop_reason=StopReason.LLM_FAILURE,
                iterations=[],
                best_iteration=None,
                final_code=None,
                reflections=[],
                error=str(exc),
            )
        if self.on_plan is not None:
            self.on_plan(plan)
        return self._iterate(problem, plan)

    def _iterate(self, problem: AlgorithmProblem, plan: CodePlan) -> ReflectionResult:
        records: list[IterationRecord] = []
        reflections: list[str] = []
        critiques_by_hash: dict[str, Critique] = {}
        stagnant_submissions = 0
        stop_reason = StopReason.MAX_ITERATIONS
        error: str | None = None

        for iteration in range(1, self.max_iterations + 1):
            previous = records[-1] if records else None
            memory = reflections[-self.memory_window :] if self.memory_window else []
            try:
                draft = self.coder.write(
                    problem,
                    plan,
                    previous_code=previous.code if previous else None,
                    critique=previous.critique if previous else None,
                    reflections=memory,
                )
            except LLMError as exc:
                logger.error("coder failed on iteration %d: %s", iteration, exc)
                stop_reason, error = StopReason.LLM_FAILURE, str(exc)
                break

            digest = sha256(draft.module_code)
            if digest in critiques_by_hash:
                stagnant_submissions += 1
                cached = critiques_by_hash[digest]
                logger.warning(
                    "iteration %d resubmitted identical code (%d/%d)",
                    iteration,
                    stagnant_submissions,
                    self.stagnation_limit,
                )
                base = cached.feedback or RevisionFeedback(
                    root_cause="unchanged code", revision_instructions=["Change the implementation."], reflection=""
                )
                critique = cached.model_copy(
                    update={
                        "feedback": base.model_copy(
                            update={
                                "revision_instructions": [
                                    "You resubmitted byte-identical code; the same checks fail. Change the implementation.",
                                    *base.revision_instructions,
                                ]
                            }
                        )
                    }
                )
            else:
                critique = self.critic.evaluate(draft.module_code, plan)
                critiques_by_hash[digest] = critique

            record = IterationRecord(
                iteration=iteration,
                code=draft.module_code,
                code_sha256=digest,
                rationale=draft.rationale,
                critique=critique,
            )
            records.append(record)
            if self.on_iteration is not None:
                self.on_iteration(record)

            if critique.passed:
                stop_reason = StopReason.PASSED
                break
            if stagnant_submissions >= self.stagnation_limit:
                stop_reason = StopReason.STAGNATED
                break
            if critique.feedback is not None and critique.feedback.reflection:
                reflections.append(f"Iteration {iteration}: {critique.feedback.reflection}")

        best = self._best(records)
        return ReflectionResult(
            problem=problem.name,
            plan=plan,
            stop_reason=stop_reason,
            iterations=records,
            best_iteration=best.iteration if best else None,
            final_code=best.code if best else None,
            reflections=reflections,
            error=error,
        )

    @staticmethod
    def _best(records: list[IterationRecord]) -> IterationRecord | None:
        """Passing iteration if any, else highest score (later wins ties)."""
        if not records:
            return None
        for record in records:
            if record.critique.passed:
                return record
        return max(records, key=lambda r: (r.critique.report.score, r.iteration))


def build_loop(
    problem: AlgorithmProblem,
    *,
    planner_llm: StructuredLLM,
    coder_llm: StructuredLLM,
    critic_llm: StructuredLLM | None = None,
    max_iterations: int = 4,
    on_iteration: IterationHook | None = None,
    on_plan: PlanHook | None = None,
) -> ReflectionLoop:
    """Convenience wiring used by labs: one LLM object may serve several roles."""
    return ReflectionLoop(
        PlannerAgent(planner_llm),
        CoderAgent(coder_llm),
        CodeCritic(problem, llm=critic_llm),
        max_iterations=max_iterations,
        on_iteration=on_iteration,
        on_plan=on_plan,
    )
