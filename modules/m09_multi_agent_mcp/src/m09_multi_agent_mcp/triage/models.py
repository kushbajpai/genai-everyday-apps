"""Typed payloads exchanged by the SoftwareBugTriager swarm.

Each payload carries a ``kind`` literal; :data:`SwarmPayload` is the discriminated
union the supervisor routes on.  LLM-facing schemas (``*Assessment``, ``*Hypothesis``,
``PatchDraft``) are kept separate from the payloads so that facts the code can
compute (file paths, line numbers, hashes) are never delegated to the model.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class SwarmRole(StrEnum):
    SUPERVISOR = "supervisor"
    TRIAGE = "triage"
    CODE_ANALYSIS = "code_analysis"
    PATCH = "patch"
    REVIEWER = "reviewer"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ------------------------------------------------------------------ domain
class StackFrame(_Frozen):
    file: str
    line: int = Field(ge=1)
    function: str
    code: str | None = None


class TextEdit(_Frozen):
    """Search/replace edit: ``old`` must occur exactly once in the file."""

    old: str = Field(min_length=1)
    new: str


class ReviewFinding(_Frozen):
    rule: str
    severity: Literal["error", "warning"]
    message: str
    path: str | None = None
    line: int | None = None


# -------------------------------------------------------------- LLM outputs
class TriageAssessment(BaseModel):
    severity: Literal["sev1", "sev2", "sev3", "sev4"]
    summary: str = Field(description="One sentence: user-visible impact and trigger.")


class RootCauseHypothesis(BaseModel):
    root_cause: str = Field(description="Two sentences max: why the failing line fails for this input.")
    confidence: float = Field(ge=0, le=1)


class PatchDraft(BaseModel):
    edits: list[TextEdit] = Field(min_length=1, description="Minimal search/replace edits to the source file.")
    test_code: str = Field(description="New pytest test function(s) to APPEND to the test file.")
    rationale: str


# ------------------------------------------------------------------ payloads
class IssueReport(_Frozen):
    kind: Literal["issue_report"] = "issue_report"
    issue_id: str
    source: Literal["github", "jira"]
    title: str
    body: str
    labels: list[str] = Field(default_factory=list)


class TriageResult(_Frozen):
    kind: Literal["triage_result"] = "triage_result"
    issue_id: str
    exception_type: str
    exception_message: str
    frames: list[StackFrame]
    suspect: StackFrame
    severity: Literal["sev1", "sev2", "sev3", "sev4"]
    summary: str


class AnalysisResult(_Frozen):
    kind: Literal["analysis_result"] = "analysis_result"
    issue_id: str
    file_path: str
    line: int
    function: str
    snippet: str
    file_sha256: str
    test_file_path: str
    related_tests: list[str]
    root_cause: str
    confidence: float
    exception_type: str


class PatchProposal(_Frozen):
    kind: Literal["patch_proposal"] = "patch_proposal"
    issue_id: str
    revision: int = Field(ge=1)
    file_path: str
    original_sha256: str
    edits: list[TextEdit]
    new_content: str
    test_file_path: str
    test_code: str
    new_test_content: str
    rationale: str


class ReviewVerdict(_Frozen):
    kind: Literal["review_verdict"] = "review_verdict"
    issue_id: str
    revision: int
    approved: bool
    findings: list[ReviewFinding]
    tests_before_fix: str = Field(description="'failed' is what we want for the new regression test")
    tests_after_fix: str = Field(description="'passed' is required for approval")


class RevisionRequest(_Frozen):
    kind: Literal["revision_request"] = "revision_request"
    issue_id: str
    analysis: AnalysisResult
    previous: PatchProposal
    verdict: ReviewVerdict


SwarmPayload = Annotated[
    IssueReport | TriageResult | AnalysisResult | PatchProposal | ReviewVerdict | RevisionRequest,
    Field(discriminator="kind"),
]


class SwarmEnvelope(_Frozen):
    message_id: str
    correlation_id: str
    hop: int = Field(ge=0)
    sender: SwarmRole
    recipient: SwarmRole
    payload: SwarmPayload


SwarmStatus = Literal["approved", "rejected", "deadlock", "timeout", "failed"]


class SwarmOutcome(BaseModel):
    status: SwarmStatus
    reason: str
    issue_id: str
    hops: int
    revisions: int
    patch: PatchProposal | None = None
    verdicts: list[ReviewVerdict] = Field(default_factory=list)
    transcript: list[SwarmEnvelope] = Field(default_factory=list)
