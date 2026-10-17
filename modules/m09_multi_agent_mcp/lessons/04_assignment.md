# Capstone: The SoftwareBugTriager Multi-Agent Swarm

You will build an autonomous, supervised swarm that takes a bug report straight from a GitHub or Jira issue and produces a **reviewed patch with a regression test**. It reads the codebase only through an MCP tool server, and it must terminate predictably even when its agents disagree forever. This is the shape of real "AI on-call" and "auto-fix" systems. What separates the ones you can deploy from the ones that make headlines is in the constraints section.

## Problem Statement: The SoftwareBugTriager Swarm

Your platform team gets dozens of crash reports a week. Most are shallow (a missing guard, an unhandled empty input), but each costs an engineer 30-60 minutes to locate, fix, test and get reviewed. Build a swarm of four specialist agents under a supervisor:

```text
              IssueReport (GitHub/Jira JSON)
                         │
                         ▼
               ┌───────────────────┐     routing table + guards:
               │  SwarmSupervisor  │     max hops, max revisions,
               │  (deterministic)  │     cycle fingerprints, timeouts
               └─┬────┬────┬────┬──┘
     IssueReport │    │    │    │ PatchProposal
                 ▼    │    │    ▼
          ┌────────┐  │    │  ┌──────────┐   rejected ─► RevisionRequest ─► Patch
          │ Triage │  │    │  │ Reviewer │   approved ─► DONE
          └────────┘  │    │  └────┬─────┘
           TriageResult    │       │ style, API, test contract, red/green tests
                      ▼    │       │
              ┌──────────┐ │       │
              │   Code   │ │       │
              │ Analysis │ │       │
              └────┬─────┘ │       │
    AnalysisResult │       ▼       │
                   │  ┌───────┐    │
                   └─►│ Patch │◄───┘
                      └───────┘
     Code Analysis, Patch and Reviewer read the repo ONLY through an MCP tool server
     (list_repo_files, read_repo_file, search_repo) confined to the repo root.
```

1. **Triage Agent** parses the error trace out of the issue body and identifies the exception and the innermost frame that belongs to *your* code, skipping framework and library frames. It assigns a severity.
2. **Code Analysis Agent** maps the reported path (from the production server's filesystem) onto the repository, reads the file **through MCP**, verifies that the reported line still contains the reported code, finds the enclosing function and the related tests, and states a root-cause hypothesis.
3. **Patch Agent** writes a minimal fix and a regression unit test.
4. **Reviewer Agent** validates the patch against the repository's style guide, confirms that no public signature or existing test signature changed, and runs the tests: the new test must **fail on the old code and pass on the new code**.

If the reviewer rejects a patch, its findings go back to the Patch Agent for a revision, up to a budget.

## Functional Requirements

**FR1 - Intake.** Accept an `IssueReport` (`issue_id`, `source: "github" | "jira"`, `title`, `body`, `labels`). Parse the **last** Python traceback in the body: chained exceptions print the root cause last. Extract every frame (`file`, `line`, `function`, `code`), the exception type and the exception message.

**FR2 - Triage.** Pick the innermost frame that isn't third-party (`site-packages`, `dist-packages`, `/lib/python`, `<frozen ...>`). Assign a severity `sev1..sev4`, from an LLM assessment or, without an LLM, from labels (`p0→sev1`, `p1→sev2`, `p2→sev3`, otherwise `sev3`). Produce a one-sentence impact summary.

**FR3 - Code analysis via MCP.** Using only MCP tools:
- list repository files and map each reported path to a repo path by **longest common path suffix**; refuse to guess on a tie;
- read the file and **verify** that the code on the reported line equals the frame's code. If it doesn't, relocate the line by an exact unique match, or fail with a "deployed source differs" error;
- determine the enclosing function (AST, not regex) and the related test files (search `tests/` for the function name);
- choose the test file (`tests/test_<module>.py` if it exists);
- record the file's SHA-256 so later stages can detect concurrent changes;
- ask the LLM for a root-cause hypothesis with a confidence score. The final confidence is the minimum of the model's confidence and your line-verification confidence.

**FR4 - Patch.** Ask the LLM for **search/replace edits** (not a full file) plus test code to *append* to the test file. Apply the edits deterministically: each `old` must match exactly once. Retry once with the error if an edit doesn't apply or is a no-op. Re-read the file via MCP and refuse to patch if its hash changed since analysis. On a revision, include the previous attempt and every reviewer finding in the prompt.

**FR5 - Review.** Approve only if all of the following hold:
- **Style** (`STYLE.md` in the sample repo): E501 (≤100 chars), W191 (no tab indentation), W291 (no trailing whitespace), E722 (no bare `except:`), T201 (no `print()` in library code), and syntax validity. Check **only lines the patch changed**, so pre-existing debt can't block every fix.
- **API001**: no public function or method in the patched file was removed, and no signature changed.
- **TST001**: no existing test was removed, renamed, redefined or shadowed by a duplicate name. **TST002**: at least one new `test_*` function exists.
- **Red/green**: in a sandbox copy of the repo, the suite with only the new tests **fails** (the test reproduces the bug), and the suite with the fix **passes**.
- **STALE**: the patch's `original_sha256` matches the current file.

**FR6 - Supervision.** Route deterministically, enforce the deadlock and timeout guards below, and return a typed `SwarmOutcome` with `status ∈ {approved, rejected, deadlock, timeout, failed}`, a human-readable `reason`, hop and revision counts, the final patch, every verdict, and the full transcript.

**FR7 - Never modify the real repository.** All test runs happen in a temporary copy.

## Constraints: Typed Payloads, Deterministic Routing, Deadlock Handling

**C1 - Typed inter-agent payloads.** Every hand-off is a Pydantic v2 model with `frozen=True, extra="forbid"` and a `kind: Literal[...]` tag. They're combined into a discriminated union carried by a `SwarmEnvelope(message_id, correlation_id, hop, sender, recipient, payload)`. Keep LLM-output schemas (`TriageAssessment`, `RootCauseHypothesis`, `PatchDraft`) separate from payloads. **Paths, line numbers and hashes are computed by code**, never taken from the model.

**C2 - Deterministic supervisor routing.** Routing is a table from payload kind to recipient role. The only content-dependent branch is `ReviewVerdict.approved`. No LLM in the supervisor. The supervisor validates that each agent returned the payload type expected for its role; anything else is a `failed` outcome ("protocol violation").

**C3 - Graceful deadlock handling.**
- `max_revisions`: rejected verdicts beyond the budget end the run as `rejected`.
- `max_hops`: the total number of agent invocations is capped, and exceeding it ends the run as `deadlock`.
- **Cycle detection**: fingerprint `(recipient, canonical JSON of the payload excluding volatile fields such as revision)`. A repeated fingerprint ends the run as `deadlock` *before* the duplicate is delivered, for example when the Patch Agent resubmits an already-rejected patch.
- **Timeouts**: a per-agent timeout and a total wall-clock budget end the run as `timeout`. Make the clock injectable for tests.
- Agent exceptions (including LLM errors and validation errors) are caught and become `failed`, with the agent named in the reason.

**C4 - MCP boundary.** The Code Analysis, Patch and Reviewer agents access the repository only through a `ToolCaller.call_tool(name, args) -> dict` interface. In production it's backed by a live MCP stdio session to a server whose repo tools are confined to the repository root. In unit tests it's backed by an in-process caller with identical tool names and result shapes.

**C5 - LLM access** goes through a `StructuredLLM` protocol (`claude-opus-5-5` via the `anthropic` SDK in production, a scripted fake in tests). No sampling parameters, adaptive thinking, explicit `effort`, and handle `refusal` / `max_tokens` stop reasons as typed errors.

**C6 - Offline tests.** The full pytest suite runs with no network and no API key, including at least one test that spawns the real MCP server over stdio.

## The Sample Repository and Issue Fixture

`labs/sample_repo/` is a small `inventory-service` with its own `pytest.ini` (`pythonpath = .`), so it runs standalone:

```text
labs/sample_repo/
  STYLE.md                 rules E501 W191 W291 E722 T201 API001 TST001 TST002
  pytest.ini
  inventory/models.py      Order(sku, quantity, unit_price, discount)
  inventory/pricing.py     order_total, revenue_by_sku, average_order_value   <- the bug
  inventory/reports.py     region_summary (calls average_order_value)
  tests/test_pricing.py    4 tests (all pass on the buggy code)
  tests/test_reports.py    1 test
```

The bug, at `inventory/pricing.py` line 30:

```python
def average_order_value(orders: Sequence[Order]) -> float:
    """Return the mean order total for ``orders``."""
    totals = [order_total(order) for order in orders]
    return round(sum(totals) / len(totals), 2)
```

The existing suite passes, because no test covers an empty region. That's typical of real bugs, and it's exactly why the reviewer demands a red-then-green regression test.

The issue fixture `labs/data/issue_1234.json` is a GitHub issue whose body embeds a Sentry traceback from the production host:

```text
Traceback (most recent call last):
  File "/srv/app/.venv/lib/python3.13/site-packages/flask/app.py", line 1511, in wsgi_app
    response = self.full_dispatch_request()
  File "/srv/app/dashboard/views.py", line 42, in region_tile
    return jsonify(region_summary(region, orders))
  File "/srv/app/inventory/reports.py", line 19, in region_summary
    "aov": average_order_value(orders),
  File "/srv/app/inventory/pricing.py", line 30, in average_order_value
    return round(sum(totals) / len(totals), 2)
ZeroDivisionError: division by zero
```

Note the traps: a third-party Flask frame, a frame from a module (`dashboard/views.py`) that isn't in this repository, and absolute production paths (`/srv/app/...`) that must be mapped onto repo-relative paths.

## Edge Cases You Must Handle

| Edge case | Required behaviour |
|---|---|
| Issue body has no traceback | Triage fails with a clear `failed` outcome, with no guessing from prose |
| Chained exceptions ("During handling of the above exception...") | Use the last traceback |
| Every frame is third-party | `failed`: escalate to the dependency owner |
| Reported path matches two repo files equally (`a/utils.py`, `b/utils.py`) | Refuse to map; try the next frame or fail |
| Reported line no longer holds the reported code (deploy skew) | Relocate by unique exact match, otherwise fail with "deployed source differs" |
| Test file doesn't exist yet | Create it (new content = test code only) |
| LLM edit `old` text matches 0 or 2+ times | Retry once with the error, then fail |
| LLM edit makes no change | Treat as a failed attempt |
| File changed between analysis and patch/review | Patch refuses; reviewer reports `STALE` |
| New test redefines an existing test name | `TST001` rejection |
| New test passes on the unpatched code | `TST002` rejection ("does not reproduce the bug") |
| Fix changes a public signature to make the bug "go away" | `API001` rejection |
| Patch agent resubmits the identical rejected patch | `deadlock` via cycle detection, before the reviewer runs again |
| Reviewer never satisfied | `rejected` after `max_revisions` |
| Agent hangs (API stall) | `timeout` after `agent_timeout_s`; the supervisor returns promptly |
| Agent returns the wrong payload type | `failed` (protocol violation) |
| pytest in the sandbox hangs | Test-run timeout reported as a review finding |

## Deliverables and How to Run

1. A `triage/` package (or equivalent) with: `models.py` (payloads), a traceback parser, the four agents, the review gates, and the supervisor.
2. A runner that connects to the MCP server over **stdio**, wires the agents with a `ToolCaller` backed by the live session, runs the swarm on `issue_1234.json`, and prints the routing transcript, the outcome and the unified diff.
3. A pytest suite, fully offline, that covers at least:
   - multi-step routing order for the happy path, asserting the exact sequence of `(sender, recipient, kind)`;
   - a reviewer rejection followed by a patch revision and approval, with the reviewer's findings visible in the revision prompt;
   - each deadlock guard (cycle, max hops, max revisions), the per-agent timeout and the total timeout;
   - agent failure and protocol violation;
   - each reviewer rule (style, API001, TST001, TST002 red/green, STALE);
   - one end-to-end run over a real MCP stdio subprocess.

Reference commands for the benchmark solution:

```bash
cd modules/m09_multi_agent_mcp
python labs/lab05_bug_triage_swarm.py                    # offline: scripted Claude, real MCP server, real pytest sandbox
python labs/lab05_bug_triage_swarm.py --max-revisions 0  # observe a "rejected" outcome
python labs/lab05_bug_triage_swarm.py --live             # claude-opus-5-5 (ANTHROPIC_API_KEY)
python -m pytest tests -q
```

In the offline script, the Patch Agent's first draft deliberately violates E501 (a 103-character comment line), so the reviewer → revision → approval loop runs every time.

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Typed messaging** | Pydantic models for each hand-off | Discriminated union + envelope with correlation id and hop; frozen, `extra="forbid"` | LLM-output schemas separate from payloads; all facts (paths, lines, hashes) computed by code; transcript round-trips through JSON |
| **Routing** | Fixed sequence of calls | Table-driven routing on payload kind; reviewer verdict is the only content branch | Output type validated per role; protocol violations become typed `failed` outcomes; no LLM in the control path |
| **Deadlock & timeouts** | Max revisions | + max hops + per-agent timeout | + cycle fingerprints that stop duplicates *before* delivery, total deadline with an injectable clock, and every exit is a typed outcome with a reason |
| **Triage & analysis** | Regex finds the last frame | Skips third-party frames; maps paths by suffix; AST-based enclosing function | Refuses ambiguous mappings; verifies the reported line against the source and relocates on drift; confidence reflects verification |
| **MCP integration** | Agents read files directly from disk | Agents use an MCP client against your server | Live stdio session with a correct lifecycle; root-confined, deny-listed, size-capped repo tools; tool errors surface as `isError` and become agent errors |
| **Patch generation** | LLM returns a whole file | Search/replace edits applied deterministically | Exact-once matching, bounded retry with the error fed back, hash check against concurrent edits, reviewer findings drive revisions |
| **Review gates** | Runs the test suite | Style + API + test-contract checks | Style only on changed lines; red-before-green proof in a sandbox copy with a clean env and a timeout; the real repo is never touched |
| **Testing** | Happy path test | Rejection → revision loop and the main guards tested with scripted models | Every guard, every reviewer rule, failure and protocol-violation paths, and a real-subprocess MCP end-to-end test; suite is offline and deterministic |
| **Operability** | Prints the final patch | Prints the transcript and outcome | Structured logging, replayable transcript, unified diff output, non-zero exit code unless approved |
