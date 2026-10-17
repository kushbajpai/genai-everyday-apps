"""Hierarchical multi-agent analytics team: Supervisor -> {DataEngineer, ReportWriter}.

Topology (the supervisor is the only agent that talks to more than one peer)::

    user ──► SupervisorAgent ──DataRequest──► DataEngineerAgent ──► ReadOnlyQueryExecutor
                  ▲   │      ◄──DataFinding──
                  │   └─────ReportRequest──► ReportWriterAgent
                  └─────────ReportResult────

Design choices worth copying:

* **Isolated message passing.**  Workers receive only their envelope's payload.  The
  data engineer never sees the user's raw request or the writer's prompt; the writer
  never sees SQL errors it cannot act on.  Smaller context = cheaper, less distractible.
* **A bus, not direct calls.**  Every hop goes through :class:`MessageBus`, which
  validates the envelope, enforces a hop budget and records a replayable transcript.
* **Bounded self-correction.**  The data engineer gets ``max_sql_attempts`` tries; a
  failed query's error message is fed back exactly once more, then the failure is
  reported as data (``DataFinding.error``) instead of an exception.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Protocol

from .llm import LLMError, StructuredLLM
from .messages import (
    AgentRole,
    DataFinding,
    DataRequest,
    DelegationPlan,
    Envelope,
    ExecutiveSummary,
    ReportRequest,
    ReportResult,
    SQLDraft,
    TeamReport,
)
from .sales_db import QueryError, ReadOnlyQueryExecutor

logger = logging.getLogger(__name__)


class TeamError(RuntimeError):
    """Unrecoverable orchestration failure (planning failed, hop budget exhausted...)."""


class Worker(Protocol):
    role: AgentRole

    def handle(self, envelope: Envelope) -> Envelope: ...


class MessageBus:
    """In-process message bus with validation, a hop budget and a transcript."""

    def __init__(self, *, max_hops: int = 20) -> None:
        self._workers: dict[AgentRole, Worker] = {}
        self._max_hops = max_hops
        self.transcript: list[Envelope] = []
        self._counter = 0

    def register(self, worker: Worker) -> None:
        if worker.role in self._workers:
            raise ValueError(f"worker for {worker.role} already registered")
        self._workers[worker.role] = worker

    def next_message_id(self, correlation_id: str) -> str:
        self._counter += 1
        return f"{correlation_id}-{self._counter:03d}"

    def send(self, envelope: Envelope) -> Envelope:
        if len(self.transcript) + 2 > self._max_hops:
            raise TeamError(f"hop budget of {self._max_hops} exhausted")
        worker = self._workers.get(envelope.recipient)
        if worker is None:
            raise TeamError(f"no worker registered for {envelope.recipient}")
        self.transcript.append(envelope)
        logger.info("%s -> %s %s", envelope.sender, envelope.recipient, envelope.payload.kind)
        reply = worker.handle(envelope)
        if reply.recipient != envelope.sender or reply.correlation_id != envelope.correlation_id:
            raise TeamError(f"{worker.role} replied to the wrong party or conversation")
        self.transcript.append(reply)
        logger.info("%s -> %s %s", reply.sender, reply.recipient, reply.payload.kind)
        return reply


def _reply(bus: MessageBus, request: Envelope, sender: AgentRole, payload: DataFinding | ReportResult) -> Envelope:
    return Envelope(
        message_id=bus.next_message_id(request.correlation_id),
        correlation_id=request.correlation_id,
        sender=sender,
        recipient=request.sender,
        hop=request.hop + 1,
        payload=payload,
    )


DATA_ENGINEER_SYSTEM = (
    "You are a senior analytics engineer. Write exactly ONE SQLite SELECT statement that answers the "
    "question using only the tables in the schema. Use ? placeholders and put literal values in params. "
    "Revenue = quantity * unit_price * (1 - discount). Round money to 2 decimals. Never modify data."
)


class DataEngineerAgent:
    role = AgentRole.DATA_ENGINEER

    def __init__(self, llm: StructuredLLM, executor: ReadOnlyQueryExecutor, bus: MessageBus, *, max_sql_attempts: int = 2) -> None:
        self._llm = llm
        self._executor = executor
        self._bus = bus
        self._max_attempts = max_sql_attempts

    def handle(self, envelope: Envelope) -> Envelope:
        request = envelope.payload
        if not isinstance(request, DataRequest):
            raise TeamError(f"data engineer cannot handle {request.kind}")
        feedback = ""
        draft: SQLDraft | None = None
        last_error: str | None = None
        for attempt in range(1, self._max_attempts + 1):
            prompt = f"<schema>\n{request.schema_ddl}\n</schema>\n<question>{request.question}</question>{feedback}"
            try:
                draft = self._llm.generate(agent=self.role.value, system=DATA_ENGINEER_SYSTEM, prompt=prompt, schema=SQLDraft)
            except LLMError as exc:
                last_error = f"LLM failure: {exc}"
                break
            try:
                result = self._executor.execute(draft.sql, draft.params)
            except QueryError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("task %s attempt %d failed: %s", request.task_id, attempt, last_error)
                feedback = (
                    f"\n<previous_attempt>\n{draft.sql}\n</previous_attempt>\n"
                    f"<error>{last_error}</error>\nFix the query."
                )
                continue
            finding = DataFinding(
                task_id=request.task_id,
                question=request.question,
                sql=draft.sql,
                params=draft.params,
                columns=result.columns,
                rows=result.rows,
                truncated=result.truncated,
                attempts=attempt,
            )
            return _reply(self._bus, envelope, self.role, finding)
        failed = DataFinding(
            task_id=request.task_id,
            question=request.question,
            sql=draft.sql if draft else "",
            params=draft.params if draft else [],
            columns=[],
            rows=[],
            truncated=False,
            attempts=self._max_attempts,
            error=last_error,
        )
        return _reply(self._bus, envelope, self.role, failed)


REPORT_WRITER_SYSTEM = (
    "You are a chief-of-staff writing for executives. Use ONLY the numbers in the findings. "
    "If a finding has an error, say what could not be determined. Be concrete and brief."
)


def render_findings(findings: list[DataFinding]) -> str:
    """Deterministic, compact rendering of findings for the writer's prompt."""
    blocks = []
    for f in findings:
        body = {"question": f.question, "columns": f.columns, "rows": f.rows[:50], "truncated": f.truncated, "error": f.error}
        blocks.append(f'<finding task="{f.task_id}">{json.dumps(body, sort_keys=True)}</finding>')
    return "\n".join(blocks)


class ReportWriterAgent:
    role = AgentRole.REPORT_WRITER

    def __init__(self, llm: StructuredLLM, bus: MessageBus) -> None:
        self._llm = llm
        self._bus = bus

    def handle(self, envelope: Envelope) -> Envelope:
        request = envelope.payload
        if not isinstance(request, ReportRequest):
            raise TeamError(f"report writer cannot handle {request.kind}")
        prompt = f"<objective>{request.objective}</objective>\n<findings>\n{render_findings(request.findings)}\n</findings>"
        summary = self._llm.generate(agent=self.role.value, system=REPORT_WRITER_SYSTEM, prompt=prompt, schema=ExecutiveSummary)
        return _reply(self._bus, envelope, self.role, ReportResult(summary=summary))


SUPERVISOR_SYSTEM = (
    "You lead an analytics team. Decompose the request into 1-5 independent questions that a SQL "
    "engineer can answer from the schema. Do not answer them yourself."
)


class SupervisorAgent:
    """Router/dispatcher: plans, delegates each sub-task, then hands findings to the writer."""

    role = AgentRole.SUPERVISOR

    def __init__(
        self,
        llm: StructuredLLM,
        executor: ReadOnlyQueryExecutor,
        *,
        max_hops: int = 20,
        max_sql_attempts: int = 2,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._llm = llm
        self._executor = executor
        self._max_hops = max_hops
        self._max_sql_attempts = max_sql_attempts
        self._ids = id_factory or self._default_ids()

    @staticmethod
    def _default_ids() -> Callable[[], str]:
        counter = iter(range(1, 1_000_000))
        return lambda: f"req{next(counter):04d}"

    def run(self, user_request: str) -> TeamReport:
        bus = MessageBus(max_hops=self._max_hops)
        bus.register(DataEngineerAgent(self._llm, self._executor, bus, max_sql_attempts=self._max_sql_attempts))
        bus.register(ReportWriterAgent(self._llm, bus))
        correlation_id = self._ids()
        schema_ddl = self._executor.schema_ddl()

        try:
            plan = self._llm.generate(
                agent=self.role.value,
                system=SUPERVISOR_SYSTEM,
                prompt=f"<schema>\n{schema_ddl}\n</schema>\n<request>{user_request}</request>",
                schema=DelegationPlan,
            )
        except LLMError as exc:
            raise TeamError(f"planning failed: {exc}") from exc

        findings: list[DataFinding] = []
        for index, analysis in enumerate(plan.analyses, start=1):
            request = Envelope(
                message_id=bus.next_message_id(correlation_id),
                correlation_id=correlation_id,
                sender=self.role,
                recipient=AgentRole.DATA_ENGINEER,
                hop=0,
                payload=DataRequest(task_id=f"t{index}", question=analysis.question, schema_ddl=schema_ddl),
            )
            reply = bus.send(request)
            if not isinstance(reply.payload, DataFinding):
                raise TeamError(f"expected data_finding, got {reply.payload.kind}")
            findings.append(reply.payload)

        if all(f.error for f in findings):
            raise TeamError("every analysis failed; refusing to write a report from no data")

        report_reply = bus.send(
            Envelope(
                message_id=bus.next_message_id(correlation_id),
                correlation_id=correlation_id,
                sender=self.role,
                recipient=AgentRole.REPORT_WRITER,
                hop=0,
                payload=ReportRequest(objective=plan.objective, findings=findings),
            )
        )
        if not isinstance(report_reply.payload, ReportResult):
            raise TeamError(f"expected report_result, got {report_reply.payload.kind}")
        return TeamReport(
            request=user_request,
            plan=plan,
            findings=findings,
            summary=report_reply.payload.summary,
            transcript=list(bus.transcript),
        )
