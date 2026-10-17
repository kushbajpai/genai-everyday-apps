"""Scripted LLM responses for the offline research lab.

Tools (search/fetch), quote verification, re-planning mechanics, heuristic
audits and the citation guard all run for real; only the model's *words*
are scripted. Evidence quotes are pulled from the corpus by sentence index so
they are guaranteed verbatim.
"""

from __future__ import annotations

import re

from ..llm import LLMOutputError, ScriptedLLM, ScriptedRequest
from .models import (
    EvaluationIssue,
    EvaluationVerdict,
    Finding,
    PlanDraft,
    PlanRevision,
    ReplanAction,
    ReportFinding,
    SubTask,
    SubTaskFindings,
    SynthesizedReport,
)
from .tools import SOLID_STATE_CORPUS

DEMO_QUESTION = "Are solid-state batteries ready for mass-market electric vehicles by 2030?"

URL_REVIEW = "https://journals.example.org/energy-materials/sulfide-electrolyte-review"
URL_VOLTACORE = "https://news.voltacore.example.com/press/2025-gigafactory"
URL_SOLIDION = "https://www.solidionmotors.example.com/blog/roadmap"
URL_NEL = "https://nel.example.gov/reports/ssb-cost-2025"
URL_DELAYS = "https://autoweekly.example.com/2026/01/solid-state-delays"
URL_MARKET = "https://marketlens.example.com/research/ssb-forecast-2030"
URL_SAFETY = "https://journals.example.org/battery-safety/thermal-runaway-ssb"
HALLUCINATED_URL = "https://www.example.com/unverified-industry-whitepaper"


def sentence(url: str, index: int) -> str:
    """Return sentence ``index`` of a corpus document, verbatim."""
    for doc in SOLID_STATE_CORPUS:
        if str(doc.url) == url:
            return re.split(r"(?<=\.)\s+", doc.content.strip())[index]
    raise KeyError(url)


def _finding(claim: str, url: str, index: int, confidence: str = "medium") -> Finding:
    return Finding(claim=claim, source_url=url, evidence_quote=sentence(url, index), confidence=confidence)  # type: ignore[arg-type]


DEMO_PLAN = PlanDraft(
    research_question=DEMO_QUESTION,
    rationale="Technology maturity, cost, timelines, safety evidence and market forecasts jointly decide readiness.",
    subtasks=[
        SubTask(
            id="T1",
            objective="Establish lab-proven performance and the main technical failure modes",
            search_query="solid-state battery energy density electrolyte",
            max_sources=2,
        ),
        SubTask(
            id="T2",
            objective="Quantify manufacturing cost versus lithium-ion and scale-up bottlenecks",
            search_query="solid-state battery manufacturing cost scale",
            max_sources=2,
        ),
        SubTask(
            id="T3",
            objective="Collect announced automaker and supplier production timelines",
            search_query="solid-state battery production timeline announced",
            max_sources=2,
            depends_on=["T2"],
        ),
        SubTask(
            id="T4",
            objective="Find real-world safety evidence from insurers",
            search_query="solid-state battery insurance actuarial claims",
            max_sources=2,
        ),
        SubTask(
            id="T5",
            objective="Obtain market-share forecasts for 2030",
            search_query="solid-state battery market share forecast",
            max_sources=2,
            depends_on=["T3"],
        ),
    ],
)

DEMO_REVISION = PlanRevision(
    action=ReplanAction.REPLACE_SUBTASK,
    reason="No insurer data is indexed; laboratory safety studies are the best available proxy.",
    new_subtasks=[
        SubTask(
            id="T4",
            objective="Assess safety evidence (thermal runaway, chemical hazards) from lab studies",
            search_query="solid-state battery safety thermal runaway",
            max_sources=2,
        ),
    ],
)

ANALYST_RESPONSES = [
    SubTaskFindings(  # T1
        summary="High lab energy density, but dendrites, stack pressure and coin-cell-only data limit maturity.",
        findings=[
            _finding("Lab cells with sulfide electrolytes exceed 400 Wh/kg.", URL_REVIEW, 0, "high"),
            _finding("Dendrite penetration at fast charge is the dominant failure mode.", URL_REVIEW, 1, "high"),
            _finding("Cycle-life evidence is mostly from coin cells, not automotive formats.", URL_REVIEW, 3),
        ],
    ),
    SubTaskFindings(  # T2
        summary="Costs are 40-90% above Li-ion; parity before 2032 needs process breakthroughs.",
        findings=[
            _finding(
                "Manufacturing cost is 40-90% higher per kWh than lithium-ion at current scale.", URL_NEL, 0, "high"
            ),
            _finding("Cost parity before 2032 requires dry-room free processing and >90% yields.", URL_NEL, 1),
        ],
    ),
    SubTaskFindings(  # T3 - both sources are vendors (the evaluator will catch this)
        summary="Vendors announce series production in 2027-2028.",
        findings=[
            _finding("VoltaCore targets series production of solid-state cells in 2027.", URL_VOLTACORE, 0),
            _finding("Solidion Motors plans solid-state packs in a premium sedan by 2028.", URL_SOLIDION, 0),
        ],
    ),
    SubTaskFindings(  # T4 (replacement)
        summary="Oxide cells delay thermal runaway; sulfides add an H2S hazard; pack-scale proof is missing.",
        findings=[
            _finding("Oxide-electrolyte cells show delayed thermal runaway onset versus liquid cells.", URL_SAFETY, 0),
            _finding("Sulfide electrolytes can release hydrogen sulfide on moisture exposure.", URL_SAFETY, 1, "high"),
            _finding("Safety advantages are unverified at pack scale.", URL_SAFETY, 2),
        ],
    ),
    SubTaskFindings(  # T5 - includes one fabricated quote that verification must reject
        summary="2-4% share of EV battery demand by 2030; below 1% in downside scenarios.",
        findings=[
            _finding("Forecast share is 2-4% of global EV battery demand by 2030.", URL_MARKET, 0, "high"),
            _finding("Downside scenarios put 2030 share below 1%.", URL_MARKET, 2),
            Finding(
                claim="Solid-state will dominate premium EVs by 2030.",
                source_url=URL_MARKET,
                evidence_quote="Solid-state batteries will dominate the premium segment by 2030.",
                confidence="medium",
            ),
        ],
    ),
    SubTaskFindings(  # F1 follow-up requested by the evaluator
        summary="Independent reporting shows timelines slipping to 2029+ with tiny pilot volumes.",
        findings=[
            _finding(
                "At least three automakers moved solid-state launches from 2027 to 2029 or later.",
                URL_DELAYS,
                0,
                "high",
            ),
            _finding("Pilot volumes are below 1% of stated capacity per supplier filings.", URL_DELAYS, 2),
        ],
    ),
]

EVALUATOR_RESPONSES = [
    EvaluationVerdict(
        verdict="revise",
        coverage_score=0.8,
        balance_score=0.45,
        summary="Timeline evidence comes exclusively from vendor announcements.",
        issues=[
            EvaluationIssue(
                category="bias",
                severity="high",
                description="Production timelines rely solely on vendor press releases with no independent verification",
                suggested_query="independent analysis solid-state battery production delays",
            ),
        ],
    ),
    EvaluationVerdict(
        verdict="accept",
        coverage_score=0.9,
        balance_score=0.8,
        summary="Vendor timelines are now counterbalanced by independent reporting on delays.",
        issues=[
            EvaluationIssue(
                category="factual_gap",
                severity="low",
                description="No field data from insurers or fleets; safety evidence is laboratory-only",
            ),
        ],
    ),
]

SYNTHESIS = SynthesizedReport(
    title="Solid-State EV Batteries: Readiness for the 2030 Mass Market",
    executive_summary=(
        "Solid-state batteries are not on track for mass-market EVs by 2030. Laboratory cells exceed 400 Wh/kg, "
        "but dendrite failures, stack-pressure demands and a 40-90% cost premium persist, and independent reporting "
        "shows vendor launch dates slipping to 2029 or later. Forecasts put 2030 share at 2-4% of EV battery demand, "
        "concentrated in premium vehicles."
    ),
    key_findings=[
        ReportFinding(
            statement="Lab-scale sulfide cells exceed 400 Wh/kg, but dendrite penetration at fast charge remains the dominant failure mode.",
            citations=[URL_REVIEW],
            confidence="high",
        ),
        ReportFinding(
            statement="Manufacturing cost is 40-90% above lithium-ion per kWh; parity before 2032 needs >90% yields and new processing.",
            citations=[URL_NEL],
            confidence="high",
        ),
        ReportFinding(
            statement="Vendors announce 2027-2028 production, yet at least three automakers have moved launches to 2029+ with pilot volumes below 1% of stated capacity.",
            citations=[URL_VOLTACORE, URL_SOLIDION, URL_DELAYS],
            confidence="medium",
        ),
        ReportFinding(
            statement="Safety gains (delayed thermal runaway) are lab-only; sulfide chemistries add a hydrogen sulfide hazard.",
            citations=[URL_SAFETY],
            confidence="medium",
        ),
        ReportFinding(
            statement="Analysts forecast 2-4% of global EV battery demand by 2030, below 1% in downside scenarios.",
            citations=[URL_MARKET, HALLUCINATED_URL],
            confidence="medium",
        ),
    ],
    counterpoints_and_risks=[
        "Semi-solid designs may capture early volume and blur the 'solid-state' milestone.",
        "Vendor claims of 50% more range are unverified by independent testing.",
    ],
    limitations=["Safety evidence is laboratory-only; no insurer or fleet data was found."],
    open_questions=["Will dry-room free electrolyte processing reach production yields before 2030?"],
    overall_confidence="medium",
)


ANALYST_BY_TASK: dict[str, SubTaskFindings] = dict(
    zip(["T1", "T2", "T3", "T4", "T5", "F1"], ANALYST_RESPONSES, strict=True)
)


def _task_id(prompt: str) -> str:
    match = re.search(r"^## (?:Sub-task|Failed sub-task) (\w+)", prompt, flags=re.MULTILINE)
    return match.group(1) if match else ""


def _analyst(request: ScriptedRequest) -> SubTaskFindings:
    """Answer by sub-task id so the script stays coherent if you inject tool failures."""
    return ANALYST_BY_TASK.get(_task_id(request.prompt), SubTaskFindings(findings=[], summary="nothing relevant"))


def _replanner(request: ScriptedRequest) -> PlanRevision:
    if _task_id(request.prompt) == "T4" and "insurance actuarial" in request.prompt:
        return DEMO_REVISION
    # Unscripted situation: behave like an unusable model answer so the agent's
    # deterministic fallback (query broadening) takes over.
    raise LLMOutputError("scripted replanner has no answer for this failure")


def demo_script() -> ScriptedLLM:
    return ScriptedLLM(
        {
            "planner": [DEMO_PLAN],
            "analyst": [_analyst] * 12,
            "replanner": [_replanner] * 6,
            "evaluator": list(EVALUATOR_RESPONSES),
            "synthesizer": [SYNTHESIS],
        }
    )
