"""Deterministic supervisor for the SoftwareBugTriager swarm.

Routing is a lookup table keyed on the payload's ``kind`` - not an LLM decision.  An
LLM router is a non-deterministic branch in your control flow; here the only branch
that depends on content is "did the reviewer approve?", and that is a boolean.

Deadlock / runaway protection, in the order they are checked on every hop:

1. **Revision budget** - a rejected review loops back to the PatchAgent at most
   ``max_revisions`` times, then the run ends ``rejected``.
2. **Hop budget** - total hand-offs are capped (``max_hops``) -> ``deadlock``.
3. **Cycle detection** - a fingerprint of (recipient, payload minus volatile fields)
   that repeats means the swarm is going in circles (e.g. the patcher resubmits the
   exact patch that was just rejected) -> ``deadlock``.
4. **Timeouts** - each agent call has ``agent_timeout_s``; the whole run has
   ``total_timeout_s`` -> ``timeout``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from ..llm import LLMError
from .agents import AgentError
from .models import (
    AnalysisResult,
    IssueReport,
    PatchProposal,
    ReviewVerdict,
    RevisionRequest,
    SwarmEnvelope,
    SwarmOutcome,
    SwarmRole,
    SwarmStatus,
    TriageResult,
)

logger = logging.getLogger(__name__)


class SwarmAgent(Protocol):
    role: SwarmRole

    def handle(self, payload: Any) -> BaseModel: ...


ROUTES: dict[str, SwarmRole] = {
    "issue_report": SwarmRole.TRIAGE,
    "triage_result": SwarmRole.CODE_ANALYSIS,
    "analysis_result": SwarmRole.PATCH,
    "revision_request": SwarmRole.PATCH,
    "patch_proposal": SwarmRole.REVIEWER,
}

EXPECTED_OUTPUT: dict[SwarmRole, type[BaseModel]] = {
    SwarmRole.TRIAGE: TriageResult,
    SwarmRole.CODE_ANALYSIS: AnalysisResult,
    SwarmRole.PATCH: PatchProposal,
    SwarmRole.REVIEWER: ReviewVerdict,
}

VOLATILE_FIELDS = {"revision"}


@dataclass(frozen=True)
class SwarmLimits:
    max_hops: int = 12
    max_revisions: int = 3
    agent_timeout_s: float = 120.0
    total_timeout_s: float = 600.0


def fingerprint(recipient: SwarmRole, payload: BaseModel) -> str:
    body = payload.model_dump(mode="json", exclude=VOLATILE_FIELDS)
    canonical = json.dumps({"to": recipient.value, "payload": body}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


class SwarmSupervisor:
    def __init__(
        self,
        agents: Mapping[SwarmRole, SwarmAgent],
        limits: SwarmLimits | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        missing = set(EXPECTED_OUTPUT) - set(agents)
        if missing:
            raise ValueError(f"missing agents: {sorted(m.value for m in missing)}")
        self._agents = dict(agents)
        self._limits = limits or SwarmLimits()
        self._clock = clock

    def run(self, issue: IssueReport) -> SwarmOutcome:
        limits = self._limits
        correlation_id = f"issue-{issue.issue_id}"
        transcript: list[SwarmEnvelope] = []
        verdicts: list[ReviewVerdict] = []
        seen: set[str] = set()
        analysis: AnalysisResult | None = None
        patch: PatchProposal | None = None
        revisions = 0
        hop = 0
        deadline = self._clock() + limits.total_timeout_s
        payload: BaseModel = issue

        def finish(status: SwarmStatus, reason: str) -> SwarmOutcome:
            logger.info("swarm %s: %s (%s)", correlation_id, status, reason)
            return SwarmOutcome(
                status=status,
                reason=reason,
                issue_id=issue.issue_id,
                hops=hop,
                revisions=revisions,
                patch=patch,
                verdicts=verdicts,
                transcript=transcript,
            )

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swarm-agent")
        try:
            while True:
                # ---- terminal decisions on the reviewer's verdict
                if isinstance(payload, ReviewVerdict):
                    if payload.approved:
                        return finish("approved", f"revision {payload.revision} approved")
                    if revisions >= limits.max_revisions:
                        return finish("rejected", f"still rejected after {revisions} revision(s)")
                    assert analysis is not None and patch is not None
                    revisions += 1
                    payload = RevisionRequest(issue_id=issue.issue_id, analysis=analysis, previous=patch, verdict=payload)

                recipient = ROUTES.get(getattr(payload, "kind", ""))
                if recipient is None:
                    return finish("failed", f"no route for payload {type(payload).__name__}")

                # ---- deadlock guards
                if hop >= limits.max_hops:
                    return finish("deadlock", f"hop budget of {limits.max_hops} exhausted")
                fp = fingerprint(recipient, payload)
                if fp in seen:
                    return finish("deadlock", f"cycle detected: identical {payload.kind} sent to {recipient.value} twice")
                seen.add(fp)
                remaining = deadline - self._clock()
                if remaining <= 0:
                    return finish("timeout", f"total budget of {limits.total_timeout_s:.0f}s exhausted")

                transcript.append(
                    SwarmEnvelope(
                        message_id=f"{correlation_id}-h{hop:02d}-req",
                        correlation_id=correlation_id,
                        hop=hop,
                        sender=SwarmRole.SUPERVISOR,
                        recipient=recipient,
                        payload=payload,  # type: ignore[arg-type]
                    )
                )
                agent = self._agents[recipient]
                future = executor.submit(agent.handle, payload)
                try:
                    result = future.result(timeout=min(limits.agent_timeout_s, remaining))
                except FutureTimeoutError:
                    hop += 1
                    return finish("timeout", f"{recipient.value} exceeded {min(limits.agent_timeout_s, remaining):.2f}s")
                except (AgentError, LLMError, ValidationError) as exc:
                    hop += 1
                    return finish("failed", f"{recipient.value} failed: {exc}")
                except Exception as exc:  # an agent bug must not take down the supervisor
                    logger.exception("agent %s crashed", recipient.value)
                    hop += 1
                    return finish("failed", f"{recipient.value} crashed: {type(exc).__name__}: {exc}")
                hop += 1

                expected = EXPECTED_OUTPUT[recipient]
                if not isinstance(result, expected):
                    return finish("failed", f"{recipient.value} returned {type(result).__name__}, expected {expected.__name__}")
                transcript.append(
                    SwarmEnvelope(
                        message_id=f"{correlation_id}-h{hop - 1:02d}-res",
                        correlation_id=correlation_id,
                        hop=hop - 1,
                        sender=recipient,
                        recipient=SwarmRole.SUPERVISOR,
                        payload=result,  # type: ignore[arg-type]
                    )
                )
                if isinstance(result, AnalysisResult):
                    analysis = result
                elif isinstance(result, PatchProposal):
                    patch = result
                elif isinstance(result, ReviewVerdict):
                    verdicts.append(result)
                payload = result
        finally:
            # Python threads cannot be killed: a timed-out agent keeps running in the
            # background until it returns. For hard isolation, run agents in subprocesses.
            executor.shutdown(wait=False, cancel_futures=True)
