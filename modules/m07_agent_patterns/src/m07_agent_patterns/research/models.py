"""Schemas for the AutonomousResearchAnalyst.

Two layers on purpose:

* *Wire models* (``PlanDraft``, ``PlanRevision``, ``SubTaskFindings``,
  ``EvaluationVerdict``, ``SynthesizedReport``) are what the LLM must emit.
  They are permissive about counts so a slightly-off answer still parses and
  can be *corrected with feedback* instead of crashing the run.
* *Domain models* (``ResearchPlan`` ...) carry the invariants - 4 to 6
  sub-tasks, unique ids, dependencies only on earlier steps - and are the
  only types the executor accepts.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

MIN_SUBTASKS = 4
MAX_SUBTASKS = 6

SourceType = Literal["academic", "government", "industry_analyst", "news", "vendor", "blog"]
Confidence = Literal["low", "medium", "high"]
Severity = Literal["low", "medium", "high"]


# ------------------------------------------------------------------ tools
class SearchHit(BaseModel):
    url: str
    title: str
    snippet: str
    score: float = Field(ge=0.0, le=1.0)


class Document(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: HttpUrl
    title: str
    publisher: str
    source_type: SourceType
    published: date
    content: str
    tags: tuple[str, ...] = ()


# ------------------------------------------------------------------ planning
class SubTask(BaseModel):
    id: str = Field(pattern=r"^[TF]\d{1,2}[a-z]?$", description="T1..T6 for plan steps, F1.. for follow-ups")
    objective: str = Field(min_length=10)
    search_query: str = Field(min_length=3, max_length=200)
    max_sources: int = Field(default=2, ge=1, le=5)
    depends_on: list[str] = Field(default_factory=list)


class PlanDraft(BaseModel):
    """Wire format from the planner LLM - deliberately no count constraint."""

    research_question: str
    subtasks: list[SubTask]
    rationale: str


class ResearchPlan(BaseModel):
    """Validated, executable plan. Invariants are enforced on every revision."""

    research_question: str = Field(min_length=10)
    subtasks: list[SubTask] = Field(min_length=MIN_SUBTASKS, max_length=MAX_SUBTASKS)
    version: int = Field(default=1, ge=1)
    revision_log: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_graph(self) -> ResearchPlan:
        seen: set[str] = set()
        for task in self.subtasks:
            if task.id in seen:
                raise ValueError(f"duplicate subtask id {task.id!r}")
            unknown = [dep for dep in task.depends_on if dep not in seen]
            if unknown:
                raise ValueError(f"subtask {task.id} depends on {unknown}, which are not earlier steps")
            seen.add(task.id)
        return self

    def index_of(self, task_id: str) -> int:
        for index, task in enumerate(self.subtasks):
            if task.id == task_id:
                return index
        raise KeyError(task_id)


class ReplanAction(StrEnum):
    REPLACE_SUBTASK = "replace_subtask"
    REPLACE_REMAINING = "replace_remaining"
    DROP_SUBTASK = "drop_subtask"


class PlanRevision(BaseModel):
    """Wire format from the replanner LLM."""

    action: ReplanAction
    new_subtasks: list[SubTask] = Field(default_factory=list)
    reason: str


class ReplanTrigger(StrEnum):
    NO_SEARCH_HITS = "no_search_hits"
    ALL_FETCHES_FAILED = "all_fetches_failed"
    NO_RELEVANT_FINDINGS = "no_relevant_findings"


# ------------------------------------------------------------------ execution
class Finding(BaseModel):
    claim: str = Field(min_length=5)
    source_url: str
    evidence_quote: str = Field(min_length=10, description="Verbatim sentence copied from the source")
    confidence: Confidence


class SubTaskFindings(BaseModel):
    """Wire format from the analyst LLM."""

    findings: list[Finding]
    summary: str


class TaskStatus(StrEnum):
    COMPLETED = "completed"
    REPLANNED = "replanned"  # this attempt failed and was replaced in the plan
    ABANDONED = "abandoned"  # budgets exhausted; recorded as a known gap


class SubTaskExecution(BaseModel):
    subtask: SubTask
    status: TaskStatus
    hits: int = 0
    fetched_urls: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    rejected_findings: int = 0
    trigger: ReplanTrigger | None = None
    notes: list[str] = Field(default_factory=list)


class ReplanEvent(BaseModel):
    failed_subtask_id: str
    trigger: ReplanTrigger
    action: ReplanAction | Literal["abandon"]
    source: Literal["llm", "fallback", "budget"]
    reason: str
    plan_version_after: int


# ------------------------------------------------------------------ evaluation
class EvaluationIssue(BaseModel):
    category: Literal["bias", "factual_gap", "contradiction", "unsupported_claim", "staleness"]
    description: str
    severity: Severity
    suggested_query: str | None = None
    origin: Literal["llm", "heuristic"] = "llm"


class EvaluationVerdict(BaseModel):
    """Wire format from the evaluator LLM (heuristic issues are merged in by code)."""

    verdict: Literal["accept", "revise"]
    coverage_score: float = Field(ge=0.0, le=1.0)
    balance_score: float = Field(ge=0.0, le=1.0)
    issues: list[EvaluationIssue] = Field(default_factory=list)
    summary: str


# ------------------------------------------------------------------ synthesis
class ReportFinding(BaseModel):
    statement: str
    citations: list[str]
    confidence: Confidence


class SynthesizedReport(BaseModel):
    title: str
    executive_summary: str
    key_findings: list[ReportFinding] = Field(min_length=1)
    counterpoints_and_risks: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    overall_confidence: Confidence


class RunMetrics(BaseModel):
    search_calls: int = 0
    fetch_calls: int = 0
    fetch_failures: int = 0
    llm_calls: dict[str, int] = Field(default_factory=dict)
    replans: int = 0
    evaluation_rounds: int = 0
    followups_executed: int = 0
    citations_dropped: int = 0


class ResearchReport(BaseModel):
    research_question: str
    initial_plan: ResearchPlan
    final_plan: ResearchPlan
    executions: list[SubTaskExecution]
    replan_events: list[ReplanEvent]
    evaluations: list[EvaluationVerdict]
    report: SynthesizedReport
    unresolved_issues: list[EvaluationIssue]
    sources: dict[str, str] = Field(description="url -> 'publisher (source_type, date)'")
    metrics: RunMetrics

    def to_markdown(self) -> str:
        r = self.report
        lines = [
            f"# {r.title}",
            "",
            f"_Question:_ {self.research_question}",
            "",
            "## Executive summary",
            "",
            r.executive_summary,
            "",
        ]
        lines += ["## Key findings", ""]
        citation_numbers: dict[str, int] = {}
        for finding in r.key_findings:
            refs = []
            for url in finding.citations:
                citation_numbers.setdefault(url, len(citation_numbers) + 1)
                refs.append(f"[{citation_numbers[url]}]")
            lines.append(f"- {finding.statement} {''.join(refs)} _(confidence: {finding.confidence})_")
        for heading, items in (
            ("Counterpoints and risks", r.counterpoints_and_risks),
            ("Limitations", r.limitations),
            ("Open questions", r.open_questions),
        ):
            if items:
                lines += ["", f"## {heading}", "", *[f"- {item}" for item in items]]
        lines += ["", f"Overall confidence: **{r.overall_confidence}**", "", "## Sources", ""]
        for url, number in citation_numbers.items():
            lines.append(f"{number}. {url} - {self.sources.get(url, 'unknown source')}")
        return "\n".join(lines) + "\n"
