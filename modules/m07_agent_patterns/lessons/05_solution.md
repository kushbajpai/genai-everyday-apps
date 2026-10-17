# Benchmark Solution: AutonomousResearchAnalyst and Its Test Harness

This walkthrough covers the reference implementation in `src/m07_agent_patterns/research/` and the harness in `tests/test_m07_research_analyst.py`. Compare it with your own submission one requirement at a time. The code shown is the real code.

## Solution Architecture

```text
question
   |
   v
[Planner LLM] --PlanDraft--> ResearchPlan.validate (4-6, ids, deps) --invalid--> corrective retry (<= max_plan_attempts)
   |
   v  plan v1
+-----------------------------------------------------------------------------------------+
| execute_plan: for index over plan.subtasks (the plan may change while iterating)        |
|                                                                                         |
|   _attempt(task): search -> fetch top max_sources -> [Analyst LLM] -> _verify quotes    |
|        | ok                         | trigger (no hits / all fetches failed / 0 verified)|
|        v                            v                                                   |
|   COMPLETED, index++        within budget? --no--> ABANDONED (gap), index++             |
|                                    | yes                                                |
|                             [Re-planner LLM] -> apply_revision -> plan v(n+1)          |
|                                    | illegal / LLM down                                 |
|                                    v                                                    |
|                             broaden_query fallback  (None -> ABANDONED)                |
|                             index unchanged -> run the replacement next                |
+-----------------------------------------------------------------------------------------+
   |
   v
for round in 1..max_eval_rounds:
   audit() heuristics + [Evaluator LLM] -> merged verdict (high issue => "revise")
   accept or last round -> break
   follow-ups F1.. from unseen suggested queries (<= max_followups_per_round) -> _attempt
   |
   v
[Synthesizer LLM] -> citation guard -> limitations += unresolved -> ResearchReport (+ to_markdown)
```

| File | Responsibility |
|---|---|
| `research/models.py` | Wire models (LLM output) and domain models (invariants), trace, metrics, `ResearchReport.to_markdown()` |
| `research/tools.py` | `SearchTool`/`FetchTool` protocols, deterministic `MockSearchTool`/`MockFetchTool`, an 8-document corpus of fictional sources of mixed quality |
| `research/agent.py` | `AnalystConfig`, `apply_revision`, `broaden_query`, `AutonomousResearchAnalyst` |
| `research/offline.py` | Scripted model answers for the demo question (tools and guards still run for real) |
| `labs/run_research_analyst.py` | CLI with `--mode offline/live`, `--fail-url` failure injection, `--json-out` |

## Two-Layer Schemas: Wire Models vs Domain Invariants

The central schema decision is that **the planner's output schema does not enforce the 4-6 rule. The domain model does.**

```python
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
```

Why two layers:

- If `PlanDraft` declared `max_length=6`, a 7-step answer would fail *inside the SDK's parser* and surface as a generic `LLMOutputError`. You would lose the draft and have nothing specific to tell the model.
- With a permissive wire model, the 7-step draft parses. The domain constructor then fails with a precise message ("List should have at most 6 items"), and that message becomes the corrective prompt.
- The `_check_graph` validator runs on **every** revision, because `apply_revision` builds a new `ResearchPlan`. The invariants hold at all times, not only at plan creation.

The mock search tool shows how to make a mock realistic enough to test agent behaviour:

```python
class MockSearchTool:
    """Ranks documents by the fraction of query terms they contain.

    ``min_match`` models a real engine's relevance cut-off: an overly specific
    query whose terms the corpus does not cover returns ``[]``.
    """

    def __init__(self, corpus: Iterable[Document], *, min_match: float = 0.75) -> None:
        self._docs = list(corpus)
        self._index = {str(d.url): tokenize(" ".join([d.title, d.content, *d.tags])) for d in self._docs}
        self.min_match = min_match
        self.queries: list[str] = []

    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]:
        self.queries.append(query)
        terms = tokenize(query)
        if not terms:
            return []
        hits: list[SearchHit] = []
        for doc in self._docs:
            overlap = len(terms & self._index[str(doc.url)]) / len(terms)
            if overlap >= self.min_match:
                hits.append(
                    SearchHit(url=str(doc.url), title=doc.title, snippet=doc.content[:160], score=round(overlap, 3))
                )
        hits.sort(key=lambda h: (-h.score, h.url))
        logger.debug("search %r -> %d hits", query, len(hits))
        return hits[:limit]
```

The `min_match` cut-off is what produces *empty results for over-specific queries*, which is the condition that triggers re-planning. The corpus deliberately mixes academic, government, analyst, news, vendor and blog sources, and includes one stale 2019 hype post, so the bias and staleness heuristics have something to find.

## Plan Generation with Corrective Retries

```python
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
```

- Each validation error is flattened to `loc: msg` and fed back together with the actual count ("It had 7 sub-tasks; produce 4-6.").
- `_call` counts LLM calls per role into `RunMetrics`, so tests can assert exact call budgets.
- After `max_plan_attempts` the agent raises `ResearchAnalystError`. There is no fallback plan, by design. A template plan would answer a different question than the one asked, and that is worse than failing loudly.

## Executing Sub-Tasks and Verifying Evidence

One attempt at one sub-task:

```python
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
```

Each step can fail, and each failure has its own trigger:

| Step | Failure | Result |
|---|---|---|
| `search` raises `ToolError` | treated as zero hits, with a note | `NO_SEARCH_HITS` |
| `search` returns `[]` | | `NO_SEARCH_HITS` |
| every `fetch` raises | per-URL failures counted in `metrics.fetch_failures` | `ALL_FETCHES_FAILED` |
| analyst LLM raises `LLMError` | extractive fallback (best-overlap sentence per document) | continues |
| no finding survives `_verify` | | `NO_RELEVANT_FINDINGS` |

The verifier is the hallucination firewall:

```python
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
```

A finding survives only if it cites a document fetched *in this sub-task* and its quote is a normalised substring of that document. This turns the vague goal "don't hallucinate" into a check you can test (edge case E9). In the offline demo, the T5 analyst response includes a fabricated quote ("Solid-state batteries will dominate the premium segment by 2030."), and the trace shows `rejected=1`.

## Dynamic Re-Planning

Revisions are applied by a pure function, which makes the riskiest logic the easiest to test:

```python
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
```

- **Completed steps are frozen** (`plan.subtasks[:failed_index]` is always kept).
- **`match` on the action** keeps each case's arity rule explicit: exactly one new step for replace, at least one for replace-remaining, none for drop.
- **Re-using the failed query is illegal.** Without that rule, a lazy re-planner could loop on the same empty search until the budget runs out.
- **`broaden_query` keeps the leading half of the terms.** Planners tend to write general terms first ("solid-state battery ...") and qualifiers last ("... insurance actuarial claims"), so cutting from the end moves toward the general.

The re-planning step tries the LLM and falls back to deterministic broadening:

```python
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
```

The executor loop, with its budgets:

```python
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
```

Details to notice:

- **A `while` loop over an index, not a `for` loop over the list.** The list is *replaced* during iteration (`plan, event = outcome`). After a replan the index stays the same, so the replacement runs next. After a drop, the same index now points at the following step.
- **Budgets are tracked per *slot*, not per id.** `lineage` maps every task introduced by a revision back to the original step it replaced. A re-planner that renames `T4` to `T4b` therefore cannot reset its own budget. Tasks the revision did not touch keep their own budgets.
- **Abandonment is data, not an exception.** A `ReplanEvent(action="abandon", source="budget")` is recorded, the execution is marked `ABANDONED`, and later the audit turns it into a high-severity `factual_gap`.

Termination argument: each loop pass either increments `index` or increments `metrics.replans`, and replans are capped by `max_total_replans`. Plan length is capped at 6, so the loop runs at most `6 + max_total_replans` passes.

## The Bounded Evaluation Loop

The heuristic audit computes what can be computed:

```python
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
```

The evaluator merges the heuristic and LLM issues, and code has the final word:

```python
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
```

- **Merge and deduplicate** by `(category, normalised description)`, so a heuristic finding the model repeats is not counted twice.
- **The override line:** `final = "revise" if any(i.severity == "high" ...) else verdict.verdict`. An LLM that says "accept" while 80% of the evidence is vendor marketing is overruled (edge case E13).
- **An evaluator outage** degrades to the heuristics only, with an explicit summary that the trace and the tests can detect.

The round loop lives in `run`:

```python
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
```

The bound is exact: the evaluator is called at most `max_eval_rounds` times, follow-ups run only *between* rounds (never after the last, since nothing would evaluate them), and each round runs at most `max_followups_per_round`. The `searched` set prevents the evaluator from sending the agent back to a query it has already run.

**A judgment call worth noting:** abandoned *follow-ups* are recorded as `low`-severity gaps, while abandoned *plan steps* are `high`. A failed follow-up only means the suggested angle found nothing, and the original issue remains on record. Making follow-up failures high-severity would lock every run into `revise` and penalise the agent for trying.

## Synthesis and the Citation Guard

```python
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
```

The synthesizer is the last place a hallucination can enter, so its output is filtered against `valid_urls`, the set of URLs behind verified findings. In the offline demo the scripted synthesizer cites `https://www.example.com/unverified-industry-whitepaper`. The guard removes it, `citations_dropped=1` is recorded, and a limitation line says so. Unresolved high-severity issues force `overall_confidence="low"` whatever the model claimed.

## The Pytest Harness

The research harness has 33 test cases (including parametrised ones), and every edge case in the assignment maps to at least one test. Some patterns worth reusing:

**Per-role scripted fakes with callable responders.** `auto_findings` reads the prompt and cites the first sentence of every document it sees, so tests do not need to know which URLs a query will return:

```python
def auto_findings(request: ScriptedRequest) -> SubTaskFindings:
    """Analyst fake: cite the first sentence of every document present in the prompt."""
    from m07_agent_patterns.research.tools import SOLID_STATE_CORPUS

    findings = [
        Finding(
            claim=f"Claim from {doc.title}",
            source_url=str(doc.url),
            evidence_quote=sentence(str(doc.url), 0),
            confidence="medium",
        )
        for doc in SOLID_STATE_CORPUS
        if f"### {doc.url}" in request.prompt
    ]
    return SubTaskFindings(findings=findings, summary="auto")
```

**Exact bounds via parametrisation.** The never-satisfied evaluator uses a counter so each round suggests *new* queries. Without that, deduplication would hide a bounds bug:

```python
def _always_revise_factory() -> Callable[[ScriptedRequest], EvaluationVerdict]:
    calls = itertools.count(1)

    def respond(_: ScriptedRequest) -> EvaluationVerdict:
        n = next(calls)
        return EvaluationVerdict(
            verdict="revise",
            coverage_score=0.5,
            balance_score=0.5,
            summary="never satisfied",
            issues=[
                EvaluationIssue(
                    category="factual_gap",
                    severity="medium",
                    description=f"gap {n}-{i}",
                    suggested_query=f"new angle {n} {i}",
                )
                for i in range(3)
            ],
        )

    return respond


@pytest.mark.parametrize("rounds", [1, 2, 3])
def test_evaluation_loop_is_bounded(rounds: int) -> None:
    config = AnalystConfig(max_eval_rounds=rounds, max_followups_per_round=2)
    agent, llm = analyst_for(
        {"planner": [draft(make_tasks(4))], "evaluator": [_always_revise_factory()] * 10}, config=config
    )
    report = agent.run(QUESTION)
    assert len(llm.calls_for("evaluator")) == rounds
    assert report.metrics.evaluation_rounds == rounds
    assert report.metrics.followups_executed == 2 * (rounds - 1)
    llm_issues = [i for i in report.unresolved_issues if i.origin == "llm"]
    assert len(llm_issues) == 3  # the last round's issues are surfaced, not silently dropped
    assert all(f"Unresolved factual_gap (medium): {i.description}" in report.report.limitations for i in llm_issues)
```

**Budget exhaustion and the override in one scenario** (E6):

```python
def test_replan_budget_per_subtask_leads_to_abandonment_and_gap() -> None:
    tasks = make_tasks(4)
    tasks[2] = tasks[2].model_copy(update={"search_query": "quantum gravity telescope arrays"})
    revisions = [
        PlanRevision(
            action=ReplanAction.REPLACE_SUBTASK,
            reason=f"try {i}",
            new_subtasks=[tasks[2].model_copy(update={"search_query": q})],
        )
        for i, q in enumerate(["dark matter telescope", "galaxy survey telescope"])
    ]
    agent, llm = analyst_for(
        {"planner": [draft(tasks)], "replanner": revisions},
        config=AnalystConfig(max_replans_per_subtask=2, max_eval_rounds=1),
    )
    report = agent.run(QUESTION)
    t3 = [e for e in report.executions if e.subtask.id == "T3"]
    assert [e.status for e in t3] == [TaskStatus.REPLANNED, TaskStatus.REPLANNED, TaskStatus.ABANDONED]
    assert report.replan_events[-1].action == "abandon" and report.replan_events[-1].source == "budget"
    assert len(llm.calls_for("replanner")) == 2
    gaps = [i for i in report.evaluations[0].issues if i.category == "factual_gap" and i.origin == "heuristic"]
    assert gaps and gaps[0].severity == "high"
    assert report.evaluations[0].verdict == "revise"  # code overrides the LLM's 'accept'
    assert any("Unresolved factual_gap" in item for item in report.report.limitations)
    assert report.report.overall_confidence == "low"
```

**Regression test for a real bug.** While building this solution, prompts assembled with `textwrap.dedent` lost their heading structure as soon as an interpolated value spanned several lines. The scripted re-planner (which looks for `## Failed sub-task T4`) stopped matching, and the end-to-end test caught it. This test pins the fix down:

```python
def test_prompts_keep_markdown_headings_at_line_start() -> None:
    """Regression: textwrap.dedent + interpolated multi-line text left headings indented."""
    llm = demo_script()
    search, fetch = build_mock_tools()
    AutonomousResearchAnalyst(llm, search, fetch).run(DEMO_QUESTION)
    for call in llm.calls:
        for line in call.prompt.splitlines():
            if line.lstrip().startswith("## "):
                assert line.startswith("## "), f"indented heading in {call.role} prompt: {line!r}"
```

Run the harness:

```bash
cd /path/to/repo
python -m pytest modules/m07_agent_patterns/tests -q
```

## Running the Offline Demo

```bash
cd modules/m07_agent_patterns
python labs/run_research_analyst.py
```

**Expected output** (exit code 0). It is shown here indented by four spaces so that the report's own `#` headings do not clash with this lesson's structure; on your terminal every line starts at column 0:

```text
    === AutonomousResearchAnalyst | mode=offline ===
    question: Are solid-state batteries ready for mass-market electric vehicles by 2030?
    [plan v1]
      T1: 'solid-state battery energy density electrolyte'
      T2: 'solid-state battery manufacturing cost scale'
      T3: 'solid-state battery production timeline announced' (after T2)
      T4: 'solid-state battery insurance actuarial claims'
      T5: 'solid-state battery market share forecast' (after T3)
    [execution]
      T1  completed hits=1 fetched=1 findings=3
      T2  completed hits=1 fetched=1 findings=2
      T3  completed hits=3 fetched=2 findings=2
      T4  replanned hits=0 fetched=0 findings=0 trigger=no_search_hits
      T4  completed hits=1 fetched=1 findings=3
      T5  completed hits=1 fetched=1 findings=2 rejected=1
      F1  completed hits=1 fetched=1 findings=2
    [replan] T4 no_search_hits -> replace_subtask via llm (plan v2): No insurer data is indexed; laboratory safety studies are the best available proxy.
    [evaluation 1] revise coverage=0.80 balance=0.45
        - bias/high (llm): Production timelines rely solely on vendor press releases with no independent verification
    [evaluation 2] accept coverage=0.90 balance=0.80
        - factual_gap/low (llm): No field data from insurers or fleets; safety evidence is laboratory-only
    [metrics] search=7 fetch=7 replans=1 eval_rounds=2 followups=1 citations_dropped=1
    [metrics] llm_calls={'analyst': 6, 'evaluator': 2, 'planner': 1, 'replanner': 1, 'synthesizer': 1}

    # Solid-State EV Batteries: Readiness for the 2030 Mass Market

    _Question:_ Are solid-state batteries ready for mass-market electric vehicles by 2030?

    ## Executive summary

    Solid-state batteries are not on track for mass-market EVs by 2030. Laboratory cells exceed 400 Wh/kg, but dendrite failures, stack-pressure demands and a 40-90% cost premium persist, and independent reporting shows vendor launch dates slipping to 2029 or later. Forecasts put 2030 share at 2-4% of EV battery demand, concentrated in premium vehicles.

    ## Key findings

    - Lab-scale sulfide cells exceed 400 Wh/kg, but dendrite penetration at fast charge remains the dominant failure mode. [1] _(confidence: high)_
    - Manufacturing cost is 40-90% above lithium-ion per kWh; parity before 2032 needs >90% yields and new processing. [2] _(confidence: high)_
    - Vendors announce 2027-2028 production, yet at least three automakers have moved launches to 2029+ with pilot volumes below 1% of stated capacity. [3][4][5] _(confidence: medium)_
    - Safety gains (delayed thermal runaway) are lab-only; sulfide chemistries add a hydrogen sulfide hazard. [6] _(confidence: medium)_
    - Analysts forecast 2-4% of global EV battery demand by 2030, below 1% in downside scenarios. [7] _(confidence: medium)_

    ## Counterpoints and risks

    - Semi-solid designs may capture early volume and blur the 'solid-state' milestone.
    - Vendor claims of 50% more range are unverified by independent testing.

    ## Limitations

    - Safety evidence is laboratory-only; no insurer or fleet data was found.
    - 1 citation(s) to unverified sources were removed.

    ## Open questions

    - Will dry-room free electrolyte processing reach production yields before 2030?

    Overall confidence: **medium**

    ## Sources

    1. https://journals.example.org/energy-materials/sulfide-electrolyte-review - Journal of Energy Materials (fictional) (academic, 2025-03-14)
    2. https://nel.example.gov/reports/ssb-cost-2025 - National Energy Laboratory (fictional) (government, 2025-11-05)
    3. https://news.voltacore.example.com/press/2025-gigafactory - VoltaCore Inc. (fictional vendor) (vendor, 2025-06-02)
    4. https://www.solidionmotors.example.com/blog/roadmap - Solidion Motors (fictional vendor) (vendor, 2025-09-20)
    5. https://autoweekly.example.com/2026/01/solid-state-delays - Auto Weekly (fictional) (news, 2026-01-18)
    6. https://journals.example.org/battery-safety/thermal-runaway-ssb - Battery Safety Letters (fictional) (academic, 2025-07-30)
    7. https://marketlens.example.com/research/ssb-forecast-2030 - MarketLens Analytics (fictional) (industry_analyst, 2025-10-01)
```

Read the trace against the requirements:

- **FR-1/2:** the 5-step plan is validated; `T3` depends on `T2` and `T5` on `T3`.
- **FR-5/6:** `T4` (an insurance/actuarial query the corpus cannot answer) returns zero hits, the re-planner replaces it with a lab-safety query, and the plan moves to `v2`. Completed steps `T1`-`T3` are untouched.
- **FR-4:** `T5 ... rejected=1`: the fabricated quote is caught.
- **FR-8:** round 1 is `revise` because the timeline evidence is vendor-only, so follow-up `F1` fetches independent reporting on delays. Round 2 is `accept` with only a low-severity residual gap.
- **FR-9:** `citations_dropped=1`: the made-up whitepaper URL is removed.

**Failure injection.** Make the cost report unreachable and watch the fallbacks and the abandonment path:

```bash
python labs/run_research_analyst.py --fail-url https://nel.example.gov/reports/ssb-cost-2025
```

`T2` fails with `all_fetches_failed`. The scripted re-planner has no answer for this case, so deterministic broadening runs twice (`... manufacturing`, then `solid-state battery`). The broadened searches find documents, but none of them supports a verified finding for T2's objective, so `T2` is **abandoned** on budget. Both evaluation rounds then carry a high-severity `factual_gap`, the run finishes as `revise`, and the report's confidence is capped at `low`, with the gap listed under *Limitations*. The agent fails *honestly* rather than inventing cost data.

**Live mode.** `python labs/run_research_analyst.py --mode live --question "..."` runs the same pipeline with `claude-opus-5-5` (planner and evaluator at `effort="high"`) against the mock corpus. Questions outside the battery domain will mostly hit empty searches. That is a good way to watch re-planning and abandonment with a real model. To go further, swap `build_mock_tools()` for real search and fetch implementations that satisfy the same two protocols.
