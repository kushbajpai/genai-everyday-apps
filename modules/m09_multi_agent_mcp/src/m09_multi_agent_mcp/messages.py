"""Typed inter-agent messages for the hierarchical analytics team.

Agents never exchange free text.  Every hop is an :class:`Envelope` whose
``payload`` is one member of a *discriminated union* (``kind`` is the tag), so

* a malformed message fails validation at the boundary, not three agents later;
* routing can ``match`` on the payload type;
* the transcript is replayable JSON (``Envelope.model_dump_json()``).

The models the LLM fills in (``DelegationPlan``, ``SQLDraft``, ``ExecutiveSummary``)
are separate from the transport models: the model proposes, code disposes.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .sales_db import SqlParam


class AgentRole(StrEnum):
    SUPERVISOR = "supervisor"
    DATA_ENGINEER = "data_engineer"
    REPORT_WRITER = "report_writer"


# --------------------------------------------------------------- LLM outputs
class AnalysisRequest(BaseModel):
    question: str = Field(description="One precise, answerable-with-SQL business question.")
    rationale: str = Field(description="Why this question matters for the overall objective.")


class DelegationPlan(BaseModel):
    """Supervisor's decomposition of the user's request."""

    objective: str
    analyses: list[AnalysisRequest] = Field(min_length=1, max_length=5)


class SQLDraft(BaseModel):
    """Data engineer's proposed query. Values go in ``params``; ``sql`` uses ``?`` placeholders."""

    sql: str
    params: list[SqlParam] = Field(default_factory=list)
    explanation: str


class ExecutiveSummary(BaseModel):
    headline: str
    key_points: list[str] = Field(min_length=1, max_length=6)
    risks: list[str] = Field(default_factory=list, max_length=4)
    recommendation: str


# ----------------------------------------------------------- wire payloads
class _Payload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DataRequest(_Payload):
    kind: Literal["data_request"] = "data_request"
    task_id: str
    question: str
    schema_ddl: str = Field(description="Only the context this worker needs - not the whole conversation.")


class DataFinding(_Payload):
    kind: Literal["data_finding"] = "data_finding"
    task_id: str
    question: str
    sql: str
    params: list[SqlParam]
    columns: list[str]
    rows: list[list[SqlParam]]
    truncated: bool
    attempts: int
    error: str | None = None


class ReportRequest(_Payload):
    kind: Literal["report_request"] = "report_request"
    objective: str
    findings: list[DataFinding]


class ReportResult(_Payload):
    kind: Literal["report_result"] = "report_result"
    summary: ExecutiveSummary


Payload = Annotated[DataRequest | DataFinding | ReportRequest | ReportResult, Field(discriminator="kind")]


class Envelope(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: str
    correlation_id: str
    sender: AgentRole
    recipient: AgentRole
    hop: int = Field(ge=0)
    payload: Payload


class TeamReport(BaseModel):
    request: str
    plan: DelegationPlan
    findings: list[DataFinding]
    summary: ExecutiveSummary
    transcript: list[Envelope]
