"""AutonomousResearchAnalyst: plan -> execute (with dynamic re-planning) -> evaluate -> synthesize."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from ..llm import LLMError, StructuredLLM
from .models import (
    MAX_SUBTASKS,
    MIN_SUBTASKS,
    Document,
    EvaluationIssue,
    EvaluationVerdict,
    Finding,
    PlanDraft,
    PlanRevision,
    ReplanAction,
    ReplanEvent,
    ReplanTrigger,
    ReportFinding,
    ResearchPlan,
    ResearchReport,
    RunMetrics,
    SubTask,
    SubTaskExecution,
    SubTaskFindings,
    SynthesizedReport,
    TaskStatus,
)
from .tools import FetchTool, SearchTool, ToolError, tokenize

logger = logging.getLogger(__name__)
M = TypeVar("M", bound=BaseModel)

PLANNER_SYSTEM = f"""You are the Planner of an autonomous research analyst.
Decompose the research question into {MIN_SUBTASKS}-{MAX_SUBTASKS} sequential sub-tasks.
Each sub-task gets: id (T1, T2, ...), a specific objective, ONE keyword search query
(3-7 content words, no boolean operators), max_sources (1-5), and depends_on (ids of
EARLIER sub-tasks whose findings it needs). Cover evidence quality, counter-evidence and
quantitative data, not just the headline claim."""

ANALYST_SYSTEM = """You are a research Analyst. Extract findings relevant to the sub-task
objective from the provided documents ONLY. Every finding must cite the document URL and
copy one sentence VERBATIM from that document as evidence_quote. Prefer quantitative
claims. If nothing is relevant, return an empty findings list - never invent evidence."""

REPLANNER_SYSTEM = f"""You are the Re-planner. A sub-task returned no usable results.
Revise ONLY the failed and remaining steps (completed steps are frozen). Options:
replace_subtask (exactly one new sub-task, usually a broader or re-phrased query),
replace_remaining (rewrite all remaining steps), drop_subtask (only if the plan keeps at
least {MIN_SUBTASKS} steps). Never reuse the failed query. Keep the plan within
{MIN_SUBTASKS}-{MAX_SUBTASKS} sub-tasks."""

EVALUATOR_SYSTEM = """You are the Evaluator. Grade the aggregated findings against the
research question for (1) bias - over-reliance on one source type, vendor marketing,
missing counter-evidence; (2) factual gaps - sub-questions without evidence;
(3) contradictions; (4) unsupported claims; (5) stale sources. Score coverage and balance
0-1. For each fixable issue propose a concrete suggested_query. Verdict 'accept' only if
no high-severity issue remains."""

SYNTHESIZER_SYSTEM = """You are the Synthesizer. Write the final research report using ONLY
the verified findings provided. Every key finding must cite one or more of the given URLs.
Surface counter-evidence and limitations explicitly; state unresolved issues honestly.
Calibrate overall_confidence to the evidence quality."""

_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


class ResearchAnalystError(RuntimeError):
    """Unrecoverable failure (e.g. no valid plan could be produced)."""


@dataclass(frozen=True)
class AnalystConfig:
    max_plan_attempts: int = 3
    max_replans_per_subtask: int = 2
    max_total_replans: int = 4
    max_eval_rounds: int = 2
    max_followups_per_round: int = 2
    vendor_share_threshold: float = 0.4
    concentration_threshold: float = 0.6
    staleness_years: int = 4
    as_of: date = date(2026, 6, 1)

    def __post_init__(self) -> None:
        if self.max_plan_attempts < 1 or self.max_eval_rounds < 1:
            raise ValueError("max_plan_attempts and max_eval_rounds must be >= 1")
        if self.max_replans_per_subtask < 0 or self.max_total_replans < 0 or self.max_followups_per_round < 0:
            raise ValueError("replan/follow-up budgets must be >= 0")


def apply_revision(plan: ResearchPlan, failed_index: int, revision: PlanRevision, failed_query: str) -> ResearchPlan:
    """Apply a revision to the not-yet-completed suffix of ``plan``; re-validate invariants.

    Raises ``ValueError`` / ``ValidationError`` for illegal revisions.
    """
    completed = plan.subtasks[:failed_index]
    remaining = plan.subtasks[failed_index + 1 :]
    new = revision.new_subtasks
    match revision.action:
        case ReplanAction.REPLACE_SUBTASK:
            if len(new) != 1:
                raise ValueError("replace_subtask requires exactly one new subtask")
            subtasks = [*completed, new[0], *remaining]
        case ReplanAction.REPLACE_REMAINING:
            if not new:
                raise ValueError("replace_remaining requires at least one new subtask")
            subtasks = [*completed, *new]
        case ReplanAction.DROP_SUBTASK:
            if new:
                raise ValueError("drop_subtask must not include new subtasks")
            subtasks = [*completed, *remaining]
    if any(_normalize(t.search_query) == _normalize(failed_query) for t in new):
        raise ValueError("revision reuses the query that just returned no results")
    return ResearchPlan(
        research_question=plan.research_question,
        subtasks=subtasks,
        version=plan.version + 1,
        revision_log=[*plan.revision_log, f"v{plan.version + 1}: {revision.action.value} - {revision.reason}"],
    )


def broaden_query(query: str) -> str | None:
    """Deterministic fallback: keep the leading half of the terms (most general first)."""
    terms = query.split()
    if len(terms) <= 2:
        return None
    return " ".join(terms[: math.ceil(len(terms) / 2)])


class AutonomousResearchAnalyst:
    def __init__(
        self,
        llm: StructuredLLM,
        search: SearchTool,
        fetch: FetchTool,
        config: AnalystConfig | None = None,
    ) -> None:
        self.llm = llm
        self.search = search
        self.fetch = fetch
        self.config = config or AnalystConfig()
        self._reset()

    def _reset(self) -> None:
        self.metrics = RunMetrics()
        self._documents: dict[str, Document] = {}
        self._question = ""

    def _call(self, role: str, system: str, prompt: str, output_model: type[M]) -> M:
        self.metrics.llm_calls[role] = self.metrics.llm_calls.get(role, 0) + 1
        return self.llm.generate(role=role, system=system, prompt=prompt, output_model=output_model)

    # ================================================================ (a) plan
    def generate_plan(self, question: str) -> ResearchPlan:
        feedback = ""
        last_error = ""
        for attempt in range(1, self.config.max_plan_attempts + 1):
            prompt = f"## Research question\n{question}\n\n## Tools\n- search(query) -> ranked hits\n- fetch(url) -> document{feedback}"
            draft = self._call("planner", PLANNER_SYSTEM, prompt, PlanDraft)
            try:
                plan = ResearchPlan(
                    research_question=question, subtasks=draft.subtasks, revision_log=["v1: initial plan"]
                )
            except ValidationError as exc:
                last_error = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
                logger.warning("plan attempt %d rejected: %s", attempt, last_error)
                feedback = (
                    f"\n\n## Your previous plan was rejected\n{last_error}\n"
                    f"It had {len(draft.subtasks)} sub-tasks; produce {MIN_SUBTASKS}-{MAX_SUBTASKS}."
                )
                continue
            logger.info("plan accepted on attempt %d with %d subtasks", attempt, len(plan.subtasks))
            return plan
        raise ResearchAnalystError(f"no valid plan after {self.config.max_plan_attempts} attempts: {last_error}")

    # ================================================================ (b) execute
    def _context_for(self, task: SubTask, executions: list[SubTaskExecution]) -> str:
        relevant = [e for e in executions if e.subtask.id in task.depends_on and e.status is TaskStatus.COMPLETED]
        if not relevant:
            return ""
        lines = ["\n## Findings from prerequisite sub-tasks"]
        for execution in relevant:
            lines += [f"- ({execution.subtask.id}) {f.claim} [{f.source_url}]" for f in execution.findings]
        return "\n".join(lines)

    def _verify(self, findings: list[Finding], docs: dict[str, Document]) -> tuple[list[Finding], int]:
        """Keep only findings whose URL was fetched and whose quote appears verbatim in it."""
        kept: list[Finding] = []
        for finding in findings:
            doc = docs.get(finding.source_url)
            if doc is None or _normalize(finding.evidence_quote) not in _normalize(doc.content):
                logger.warning("rejected unverifiable finding citing %s", finding.source_url)
                continue
            kept.append(finding)
        return kept, len(findings) - len(kept)

    def _extractive_fallback(self, task: SubTask, docs: dict[str, Document]) -> list[Finding]:
        """LLM-free degradation: pick the sentence with the best term overlap per document."""
        terms = tokenize(f"{task.objective} {task.search_query}")
        findings: list[Finding] = []
        for url, doc in docs.items():
            sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", doc.content) if len(s.strip()) >= 10]
            if not sentences:
                continue
            best = max(sentences, key=lambda s: len(terms & tokenize(s)))
            findings.append(Finding(claim=best, source_url=url, evidence_quote=best, confidence="low"))
        return findings

    def _attempt(self, task: SubTask, executions: list[SubTaskExecution]) -> SubTaskExecution:
        execution = SubTaskExecution(subtask=task, status=TaskStatus.COMPLETED)
        self.metrics.search_calls += 1
        try:
            hits = self.search.search(task.search_query, limit=task.max_sources * 2)
        except ToolError as exc:
            execution.notes.append(f"search failed: {exc}")
            hits = []
        execution.hits = len(hits)
        if not hits:
            execution.trigger = ReplanTrigger.NO_SEARCH_HITS
            return execution

        docs: dict[str, Document] = {}
        for hit in hits:
            if len(docs) >= task.max_sources:
                break
            self.metrics.fetch_calls += 1
            try:
                doc = self.fetch.fetch(hit.url)
            except ToolError as exc:
                self.metrics.fetch_failures += 1
                execution.notes.append(f"fetch failed: {exc}")
                continue
            docs[str(doc.url)] = doc
        execution.fetched_urls = list(docs)
        self._documents.update(docs)
        if not docs:
            execution.trigger = ReplanTrigger.ALL_FETCHES_FAILED
            return execution

        rendered = "\n\n".join(
            f"### {url}\n{doc.title} - {doc.publisher} ({doc.source_type}, {doc.published.isoformat()})\n{doc.content}"
            for url, doc in docs.items()
        )
        prompt = (
            f"## Research question\n{self._question}\n\n## Sub-task {task.id}\n{task.objective}"
            f"{self._context_for(task, executions)}\n\n## Documents\n{rendered}"
        )
        try:
            raw = self._call("analyst", ANALYST_SYSTEM, prompt, SubTaskFindings).findings
        except LLMError as exc:
            logger.warning("analyst LLM failed for %s (%s); using extractive fallback", task.id, exc)
            execution.notes.append("analyst fallback: extractive")
            raw = self._extractive_fallback(task, docs)
        execution.findings, execution.rejected_findings = self._verify(raw, docs)
        if not execution.findings:
            execution.trigger = ReplanTrigger.NO_RELEVANT_FINDINGS
        return execution

    def _replan(
        self, plan: ResearchPlan, index: int, failed: SubTaskExecution
    ) -> tuple[ResearchPlan, ReplanEvent] | None:
        task = failed.subtask
        assert failed.trigger is not None
        completed = "\n".join(f"- {t.id}: {t.objective} (query: {t.search_query})" for t in plan.subtasks[:index])
        remaining = "\n".join(f"- {t.id}: {t.objective} (query: {t.search_query})" for t in plan.subtasks[index + 1 :])
        # Sections are joined explicitly: textwrap.dedent() silently stops working once an
        # interpolated multi-line value introduces unindented lines.
        prompt = "\n\n".join(
            [
                f"## Research question\n{plan.research_question}",
                f"## Completed (frozen)\n{completed or '- none'}",
                f"## Failed sub-task {task.id}\nobjective: {task.objective}\n"
                f"query: {task.search_query}\ntrigger: {failed.trigger.value}",
                f"## Remaining\n{remaining or '- none'}",
                f"Current plan size: {len(plan.subtasks)} (allowed {MIN_SUBTASKS}-{MAX_SUBTASKS}).",
            ]
        )
        try:
            revision = self._call("replanner", REPLANNER_SYSTEM, prompt, PlanRevision)
            new_plan = apply_revision(plan, index, revision, task.search_query)
            source = "llm"
        except (LLMError, ValueError) as exc:  # ValidationError subclasses ValueError
            logger.warning("LLM revision for %s unusable (%s); trying deterministic broadening", task.id, exc)
            broader = broaden_query(task.search_query)
            if broader is None:
                return None
            revision = PlanRevision(
                action=ReplanAction.REPLACE_SUBTASK,
                new_subtasks=[task.model_copy(update={"search_query": broader})],
                reason=f"fallback: broadened query to '{broader}'",
            )
            new_plan = apply_revision(plan, index, revision, task.search_query)
            source = "fallback"
        event = ReplanEvent(
            failed_subtask_id=task.id,
            trigger=failed.trigger,
            action=revision.action,
            source=source,
            reason=revision.reason,
            plan_version_after=new_plan.version,
        )
        return new_plan, event

    def execute_plan(self, plan: ResearchPlan) -> tuple[ResearchPlan, list[SubTaskExecution], list[ReplanEvent]]:
        executions: list[SubTaskExecution] = []
        events: list[ReplanEvent] = []
        lineage: dict[str, str] = {}  # replacement id -> id of the original slot
        replans_per_root: Counter[str] = Counter()
        index = 0
        while index < len(plan.subtasks):
            task = plan.subtasks[index]
            execution = self._attempt(task, executions)
            if execution.trigger is None:
                executions.append(execution)
                index += 1
                continue

            root = lineage.get(task.id, task.id)
            within_budget = (
                replans_per_root[root] < self.config.max_replans_per_subtask
                and self.metrics.replans < self.config.max_total_replans
            )
            outcome = self._replan(plan, index, execution) if within_budget else None
            if outcome is None:
                execution.status = TaskStatus.ABANDONED
                executions.append(execution)
                events.append(
                    ReplanEvent(
                        failed_subtask_id=task.id,
                        trigger=execution.trigger,
                        action="abandon",
                        source="budget" if not within_budget else "fallback",
                        reason="replan budget exhausted" if not within_budget else "query cannot be broadened further",
                        plan_version_after=plan.version,
                    )
                )
                logger.warning("abandoning %s after %d replans", task.id, replans_per_root[root])
                index += 1
                continue

            untouched = plan.subtasks[index + 1 :]
            plan, event = outcome
            for new_task in plan.subtasks[index:]:
                if new_task not in untouched:  # a task the revision introduced inherits the slot's budget
                    lineage[new_task.id] = root
            execution.status = TaskStatus.REPLANNED
            executions.append(execution)
            events.append(event)
            self.metrics.replans += 1
            replans_per_root[root] += 1
            logger.info("replanned %s (%s) -> plan v%d", task.id, event.action, plan.version)
            # index unchanged: execute the replacement (or next step after a drop)
        return plan, executions, events

    # ================================================================ (c) evaluate
    def audit(self, executions: list[SubTaskExecution]) -> list[EvaluationIssue]:
        """Deterministic, quantifiable checks the LLM cannot talk its way out of."""
        issues: list[EvaluationIssue] = []
        findings = [f for e in executions if e.status is TaskStatus.COMPLETED for f in e.findings]
        types = [self._documents[f.source_url].source_type for f in findings if f.source_url in self._documents]
        if len(types) >= 3:
            counts = Counter(types)
            commercial = (counts["vendor"] + counts["blog"]) / len(types)
            if commercial > self.config.vendor_share_threshold:
                issues.append(
                    EvaluationIssue(
                        category="bias",
                        severity="high",
                        origin="heuristic",
                        description=f"{commercial:.0%} of findings come from vendor or blog sources",
                    )
                )
            top_type, top_count = counts.most_common(1)[0]
            if top_count / len(types) > self.config.concentration_threshold:
                issues.append(
                    EvaluationIssue(
                        category="bias",
                        severity="medium",
                        origin="heuristic",
                        description=f"source concentration: {top_count}/{len(types)} findings from '{top_type}' sources",
                    )
                )
        stale_cutoff = self.config.as_of.replace(year=self.config.as_of.year - self.config.staleness_years)
        stale = sorted(
            {
                f.source_url
                for f in findings
                if f.source_url in self._documents and self._documents[f.source_url].published < stale_cutoff
            }
        )
        if stale:
            issues.append(
                EvaluationIssue(
                    category="staleness",
                    severity="low",
                    origin="heuristic",
                    description=f"{len(stale)} cited source(s) older than {self.config.staleness_years} years: {', '.join(stale)}",
                )
            )
        for execution in executions:
            if execution.status is not TaskStatus.ABANDONED:
                continue
            is_followup = execution.subtask.id.startswith("F")
            # A failed plan step is a hole in the research; a failed follow-up only means the
            # evaluator's suggested angle found nothing (the originating issue speaks for itself).
            issues.append(
                EvaluationIssue(
                    category="factual_gap",
                    severity="low" if is_followup else "high",
                    origin="heuristic",
                    description=f"sub-task {execution.subtask.id} produced no usable evidence: {execution.subtask.objective}",
                )
            )
        return issues

    def evaluate(self, question: str, executions: list[SubTaskExecution]) -> EvaluationVerdict:
        heuristic = self.audit(executions)
        evidence = "\n".join(
            f"- [{e.subtask.id}] {f.claim} (source: {f.source_url}, "
            f"{self._documents[f.source_url].source_type if f.source_url in self._documents else '?'}, confidence {f.confidence})"
            for e in executions
            if e.status is TaskStatus.COMPLETED
            for f in e.findings
        )
        gaps = "\n".join(f"- {i.category}/{i.severity}: {i.description}" for i in heuristic) or "- none"
        prompt = (
            f"## Research question\n{question}\n\n## Findings\n{evidence or '- none'}\n\n## Heuristic audit\n{gaps}"
        )
        try:
            verdict = self._call("evaluator", EVALUATOR_SYSTEM, prompt, EvaluationVerdict)
        except LLMError as exc:
            logger.warning("evaluator LLM failed (%s); heuristic audit only", exc)
            completed = sum(e.status is TaskStatus.COMPLETED for e in executions)
            verdict = EvaluationVerdict(
                verdict="accept",
                coverage_score=round(completed / max(len(executions), 1), 2),
                balance_score=0.5,
                summary="LLM evaluator unavailable; verdict derived from heuristic audit only.",
            )
        merged: list[EvaluationIssue] = []
        seen: set[tuple[str, str]] = set()
        for issue in [*heuristic, *verdict.issues]:
            key = (issue.category, _normalize(issue.description))
            if key not in seen:
                seen.add(key)
                merged.append(issue)
        # Code, not the model, has the last word: an open high-severity issue forces 'revise'.
        final = "revise" if any(i.severity == "high" for i in merged) else verdict.verdict
        return verdict.model_copy(update={"issues": merged, "verdict": final})

    # ================================================================ (d) synthesize
    def synthesize(
        self,
        question: str,
        executions: list[SubTaskExecution],
        unresolved: list[EvaluationIssue],
    ) -> SynthesizedReport:
        findings = [f for e in executions if e.status is TaskStatus.COMPLETED for f in e.findings]
        valid_urls = {f.source_url for f in findings}
        evidence = "\n".join(
            f"- {f.claim} | {f.source_url} | {self._documents[f.source_url].publisher} "
            f"({self._documents[f.source_url].source_type}, {self._documents[f.source_url].published.isoformat()})"
            for f in findings
        )
        issues = "\n".join(f"- {i.category}/{i.severity}: {i.description}" for i in unresolved) or "- none"
        prompt = f"## Research question\n{question}\n\n## Verified findings\n{evidence}\n\n## Unresolved evaluation issues\n{issues}"
        try:
            report = self._call("synthesizer", SYNTHESIZER_SYSTEM, prompt, SynthesizedReport)
        except LLMError as exc:
            logger.warning("synthesizer LLM failed (%s); emitting extractive report", exc)
            report = SynthesizedReport(
                title=f"Research brief: {question}",
                executive_summary="Automated synthesis was unavailable; the verified findings are listed verbatim below.",
                key_findings=[
                    ReportFinding(statement=f.claim, citations=[f.source_url], confidence=f.confidence)
                    for f in findings
                ]
                or [ReportFinding(statement="No verified findings were collected.", citations=[], confidence="low")],
                overall_confidence="low",
            )

        # Citation guard: drop any URL the run never fetched and verified.
        cleaned: list[ReportFinding] = []
        for finding in report.key_findings:
            good = [url for url in finding.citations if url in valid_urls]
            self.metrics.citations_dropped += len(finding.citations) - len(good)
            if good:
                cleaned.append(finding.model_copy(update={"citations": good}))
            else:
                logger.warning("dropping uncited key finding: %s", finding.statement[:80])
        limitations = list(report.limitations)
        if self.metrics.citations_dropped:
            limitations.append(f"{self.metrics.citations_dropped} citation(s) to unverified sources were removed.")
        limitations += [f"Unresolved {i.category} ({i.severity}): {i.description}" for i in unresolved]
        if not cleaned:
            cleaned = [
                ReportFinding(statement="No claim survived citation verification.", citations=[], confidence="low")
            ]
        return report.model_copy(
            update={
                "key_findings": cleaned,
                "limitations": limitations,
                "overall_confidence": "low"
                if any(i.severity == "high" for i in unresolved)
                else report.overall_confidence,
            }
        )

    # ================================================================ orchestration
    def run(self, question: str) -> ResearchReport:
        self._reset()
        self._question = question
        initial = self.generate_plan(question)
        plan, executions, events = self.execute_plan(initial)

        evaluations: list[EvaluationVerdict] = []
        searched = {_normalize(e.subtask.search_query) for e in executions}
        followup_counter = 0
        for round_number in range(1, self.config.max_eval_rounds + 1):
            verdict = self.evaluate(question, executions)
            evaluations.append(verdict)
            self.metrics.evaluation_rounds = round_number
            logger.info("evaluation round %d: %s (%d issues)", round_number, verdict.verdict, len(verdict.issues))
            if verdict.verdict == "accept" or round_number == self.config.max_eval_rounds:
                break
            ranked = sorted(
                (i for i in verdict.issues if i.suggested_query and _normalize(i.suggested_query) not in searched),
                key=lambda i: {"high": 0, "medium": 1, "low": 2}[i.severity],
            )
            followups = ranked[: self.config.max_followups_per_round]
            if not followups:
                logger.info("no actionable follow-ups; stopping evaluation loop")
                break
            for issue in followups:
                assert issue.suggested_query is not None
                followup_counter += 1
                task = SubTask(
                    id=f"F{followup_counter}",
                    objective=f"Address evaluator issue ({issue.category}): {issue.description}",
                    search_query=issue.suggested_query,
                    max_sources=2,
                )
                searched.add(_normalize(issue.suggested_query))
                execution = self._attempt(task, executions)
                if execution.trigger is not None:
                    execution.status = TaskStatus.ABANDONED
                executions.append(execution)
                self.metrics.followups_executed += 1

        last = evaluations[-1]
        unresolved = [i for i in last.issues if i.severity in ("medium", "high")] if last.verdict == "revise" else []
        report = self.synthesize(question, executions, unresolved)
        cited = {url for f in report.key_findings for url in f.citations}
        sources = {
            url: f"{doc.publisher} ({doc.source_type}, {doc.published.isoformat()})"
            for url, doc in self._documents.items()
            if url in cited
        }
        return ResearchReport(
            research_question=question,
            initial_plan=initial,
            final_plan=plan,
            executions=executions,
            replan_events=events,
            evaluations=evaluations,
            report=report,
            unresolved_issues=unresolved,
            sources=sources,
            metrics=self.metrics,
        )
