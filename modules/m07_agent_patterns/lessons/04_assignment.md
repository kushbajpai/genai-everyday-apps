# Capstone Assignment: The AutonomousResearchAnalyst

You have built a Planner-Worker-Evaluator loop for code. Now apply the same patterns to a domain with no unit tests: open-ended research. Here the "evaluator" must judge bias and evidence gaps, the "worker" uses tools that sometimes return nothing, and the plan has to change while the run is in progress.

## Problem Statement

Build an `AutonomousResearchAnalyst` agent. Given a high-level research prompt such as *"Are solid-state batteries ready for mass-market electric vehicles by 2030?"*, it must:

- **(a) Plan.** Generate a structured execution plan of **4 to 6 sub-tasks**. Each has an objective and a search query, and may depend on earlier sub-tasks.
- **(b) Execute.** Run each sub-task in sequence using **mock search and fetch tools**. Extract findings from the fetched documents, and pass the findings of prerequisite sub-tasks to the sub-tasks that depend on them.
- **(c) Evaluate.** Assess the aggregated findings for **bias** (over-reliance on one source type, vendor marketing, missing counter-evidence) and **factual gaps**. Run a bounded number of follow-up searches to close fixable issues.
- **(d) Synthesize.** Produce a final report: executive summary, key findings with citations, counterpoints, limitations, open questions and an overall confidence level.

**Mandatory constraint:** the agent must support **dynamic plan modification**. If an intermediate step returns no results, the agent revises the remaining plan (replace the step, rewrite the remaining steps, or drop the step) and keeps going, without breaking the plan's invariants or looping forever.

You will be graded on a pytest harness you write yourself. Use the scripted-LLM technique from this module so the harness runs fully offline.

## Functional Requirements

**FR-1 Plan schema.** A `ResearchPlan` domain model enforces:
- `4 <= len(subtasks) <= 6` (constants `MIN_SUBTASKS`, `MAX_SUBTASKS`);
- unique sub-task ids;
- `depends_on` may reference **earlier** sub-tasks only (no forward edges, no cycles);
- per sub-task: non-trivial objective, search query of 3-200 characters, `max_sources` between 1 and 5.

**FR-2 Plan generation with correction.** If the planner model returns an invalid plan (for example 7 sub-tasks), the validation errors are sent back in a corrective prompt. After `max_plan_attempts` failures the agent raises a typed error (`ResearchAnalystError`). It never runs an invalid plan.

**FR-3 Sequential execution.** For each sub-task: `search(query)` -> fetch the top hits up to `max_sources` (skipping individual fetch failures) -> the analyst model extracts findings. Every finding carries `claim`, `source_url`, a **verbatim** `evidence_quote` and a `confidence`.

**FR-4 Evidence verification.** A finding is kept only if its `source_url` was fetched in this sub-task **and** its quote appears in that document (whitespace and case normalised). Rejected findings are counted and logged.

**FR-5 Re-planning triggers.** Re-planning fires when a sub-task produces (i) no search hits, (ii) zero successful fetches, or (iii) zero verified findings. The trigger is recorded.

**FR-6 Plan revision.** The re-planner proposes `replace_subtask`, `replace_remaining` or `drop_subtask`. Completed steps are frozen. The revised plan must pass the full FR-1 validation, its version number increments, and a revision-log entry is appended. A revision that re-uses the failed query is illegal.

**FR-7 Fallback and abandonment.** If the re-planner fails or proposes an illegal revision, a deterministic fallback broadens the query. When budgets are exhausted (`max_replans_per_subtask`, `max_total_replans`) or the query cannot be broadened further, the sub-task is **abandoned** and recorded as a known gap. The run continues.

**FR-8 Evaluation loop.** Each round combines (i) a deterministic heuristic audit (commercial-source share, source-type concentration, staleness, abandoned sub-tasks) with (ii) an LLM evaluator verdict (`accept`/`revise`, coverage and balance scores, issues with optional `suggested_query`). An open **high**-severity issue forces `revise`, whatever the model said. On `revise`, at most `max_followups_per_round` follow-up sub-tasks (with ids `F1`, `F2`, ...) run, using suggested queries that have not been searched before. The loop runs **at most `max_eval_rounds` evaluations** and stops early on `accept` or when there are no actionable follow-ups.

**FR-9 Synthesis with a citation guard.** The synthesizer may cite only URLs that were fetched and verified. Any other citation is removed and counted. A key finding left with no citations is dropped. Unresolved medium/high issues are appended to `limitations`, and any unresolved high issue caps `overall_confidence` at `low`.

**FR-10 Output.** `run(question) -> ResearchReport` containing the initial and final plans, the per-attempt execution trace, replan events, every evaluation verdict, the synthesized report, unresolved issues, source metadata and run metrics (tool calls, LLM calls per role, replans, evaluation rounds, follow-ups, dropped citations), plus `to_markdown()`.

## Constraints and Non-Functional Requirements

- **Python 3.13, Pydantic v2, standard library otherwise.** No LangChain or agent frameworks.
- **All model calls go through the `StructuredLLM` protocol** from `m07_agent_patterns.llm`, using these roles: `planner`, `analyst`, `replanner`, `evaluator`, `synthesizer`. The live adapter targets `claude-opus-5-5` with structured outputs. Never send `temperature`/`top_p`/`top_k`.
- **Tools behind protocols** (`SearchTool.search(query, *, limit)`, `FetchTool.fetch(url)`). Mocks must be deterministic, rank by relevance, return `[]` for queries the corpus does not cover, and support injecting fetch failures per URL.
- **Termination is provable.** Every loop has an explicit bound in `AnalystConfig`, and the config validates itself (budgets >= 0, rounds >= 1).
- **Graceful degradation.** Failures of the analyst, evaluator or synthesizer model must not crash the run. Provide an extractive analyst fallback, a heuristics-only evaluation and an extractive report, and record that each fallback was used.
- **Observability.** Use `logging` (no `print` in library code) at INFO for plan, replan and evaluation decisions and WARNING for rejections and fallbacks.
- **Offline tests.** `pytest` must pass with no network and no `ANTHROPIC_API_KEY`.

## Interfaces You Must Implement

```python
class AnalystConfig:                     # frozen dataclass, validated in __post_init__
    max_plan_attempts: int = 3
    max_replans_per_subtask: int = 2
    max_total_replans: int = 4
    max_eval_rounds: int = 2
    max_followups_per_round: int = 2
    vendor_share_threshold: float = 0.4
    concentration_threshold: float = 0.6
    staleness_years: int = 4
    as_of: date = date(2026, 6, 1)


class AutonomousResearchAnalyst:
    def __init__(self, llm: StructuredLLM, search: SearchTool, fetch: FetchTool,
                 config: AnalystConfig | None = None) -> None: ...
    def generate_plan(self, question: str) -> ResearchPlan: ...
    def execute_plan(self, plan: ResearchPlan) -> tuple[ResearchPlan, list[SubTaskExecution], list[ReplanEvent]]: ...
    def audit(self, executions: list[SubTaskExecution]) -> list[EvaluationIssue]: ...
    def evaluate(self, question: str, executions: list[SubTaskExecution]) -> EvaluationVerdict: ...
    def synthesize(self, question: str, executions: list[SubTaskExecution],
                   unresolved: list[EvaluationIssue]) -> SynthesizedReport: ...
    def run(self, question: str) -> ResearchReport: ...


def apply_revision(plan: ResearchPlan, failed_index: int, revision: PlanRevision,
                   failed_query: str) -> ResearchPlan: ...       # pure; raises on illegal revisions
def broaden_query(query: str) -> str | None: ...                 # pure; None when it cannot broaden
```

Separate the **wire models** the LLM emits (`PlanDraft` with no count limit, `PlanRevision`, `SubTaskFindings`, `EvaluationVerdict`, `SynthesizedReport`) from the **domain models** that carry the invariants (`ResearchPlan`). Think about why the planner's output schema should *not* enforce 4-6 sub-tasks. The answer is in the solution walkthrough.

## Edge Cases Your Harness Must Cover

| # | Scenario | Expected behaviour |
|---|---|---|
| E1 | Planner returns 3 or 7 sub-tasks | Rejected; corrective retry with the error text; success on a later valid plan |
| E2 | Planner never returns a valid plan | `ResearchAnalystError` after exactly `max_plan_attempts` calls |
| E3 | Duplicate ids / forward `depends_on` | `ValidationError` at plan construction |
| E4 | Search returns `[]` for one step | Trigger `no_search_hits`; LLM revision applied; plan version 2; execution continues |
| E5 | Re-planner re-uses the failed query, or the LLM is down | Deterministic broadening, with source recorded as `fallback` |
| E6 | Step keeps failing | Abandoned after `max_replans_per_subtask`; a high-severity `factual_gap` forces `revise`; report confidence `low` |
| E7 | Many steps failing | Total replans never exceed `max_total_replans` |
| E8 | Every fetch for a step fails | Trigger `all_fetches_failed` |
| E9 | Analyst fabricates a quote | Finding rejected; zero verified findings means trigger `no_relevant_findings` |
| E10 | `drop_subtask` would leave 3 steps; `replace_remaining` would make 7 | Revision rejected by validation |
| E11 | Evaluator always says `revise` with new queries | Exactly `max_eval_rounds` evaluator calls; `followups == cap * (rounds - 1)` |
| E12 | Evaluator suggests an already-searched query, or no queries at all | No follow-ups; loop stops early |
| E13 | All findings from vendors, LLM says `accept` | Heuristic high bias issue overrides the verdict to `revise` |
| E14 | Synthesizer cites a URL that was never fetched | Citation removed and counted; noted in limitations |
| E15 | Analyst, evaluator and synthesizer models are all down | Report still produced: extractive findings, confidence `low`, fallbacks noted |

## Grading Rubric

| Dimension | Pass | Good | Production-Ready |
|---|---|---|---|
| **Plan schema (FR-1/2)** | 4-6 sub-tasks enforced by Pydantic | + unique ids, earlier-only dependencies; corrective retry with error text | + wire vs domain model separation; bounded attempts with typed error; plan versioning and revision log |
| **Execution & tools (FR-3/4)** | Sequential search -> fetch -> extract with mocks | + per-URL fetch-failure tolerance; dependency findings passed to dependants | + verbatim quote verification; rejected-finding counts; deterministic relevance-ranked mocks with failure injection |
| **Dynamic re-planning (FR-5/6/7)** | Re-plans when search returns nothing | + all three triggers; completed steps frozen; revised plans re-validated | + per-step and global budgets; deterministic fallback; abandonment recorded as a gap; illegal revisions (reused query, invariant breaks) rejected |
| **Evaluation loop (FR-8)** | LLM evaluator called once, verdict logged | + bounded rounds; follow-ups from suggested queries | + heuristic audit merged and deduplicated; code overrides the model on high-severity issues; no repeated queries; early stop when nothing is actionable |
| **Synthesis (FR-9/10)** | Markdown report with findings | + numbered citations and sources section; unresolved issues listed | + citation guard; confidence capping; complete `ResearchReport` with metrics; extractive fallback |
| **Resilience & observability** | Crashes are rare | LLM errors caught per role | Every fallback is explicit, logged and visible in the output; no `print` in library code; validated config |
| **Test harness** | >= 8 offline tests, all green | Covers E1-E10 | Covers E1-E15 with parametrised bounds tests and an end-to-end scripted run asserting exact call counts per role |
| **Code quality** | Runs | Type hints, docstrings, small functions | Passes ruff; no placeholders or TODOs; prompts built without indentation bugs; clear module boundaries |

**Scoring guide:** *Pass* in every row is a passing submission. *Good* in 6 or more rows with no row below Pass is a strong submission. *Production-Ready* in 6 or more rows is what a reviewer would approve for deployment behind a real search API.

## Submission Checklist

- [ ] `src/.../research/models.py`, `tools.py`, `agent.py` (or your own equivalent layout), importable with no API key.
- [ ] `tests/test_*research*.py` passing with `python -m pytest modules/m07_agent_patterns/tests`.
- [ ] A lab script with `--mode offline` (scripted model, real tools and guards) and `--mode live` (Claude).
- [ ] A short README section in your lab notes explaining *one* trade-off you made, for example the follow-up cap, the abandonment policy, or the heuristic thresholds.
- [ ] Optional stretch goals: parallelise independent sub-tasks (those with no `depends_on`) using `asyncio` while keeping deterministic output order; cache `fetch` results across follow-ups; add a `contradiction` heuristic that flags numeric claims about the same quantity that disagree by more than 2x.
