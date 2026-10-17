# Lab: A Human-Approved Database Migration Agent

In this lab you'll operate a migration agent the way an on-call engineer would. The agent reads a target database schema and plans a migration from a natural-language request. It then classifies the plan's risk with an LLM and deterministic SQL rules. If the risk is high, it **halts, persists its state to SQLite and exits**. Later, in a *separate process*, a reviewer approves or rejects the plan, and the graph resumes from the saved checkpoint as if it had never stopped.

Every command is a separate `python` invocation, so you'll see for yourself that nothing lives in memory between steps.

## Lab Overview and Setup

The workflow (`src/m08_graph_orchestration/migration.py`):

```text
 START -> [inspect_schema] -> [plan_migration] <-------------------------+
                                   |                                     | revise (feedback,
                                   v                                     |  attempts < 3)
                             [assess_risk]  static rules + LLM           |
                              |         |                                |
                          low |         | high                           |
                              |   (( interrupt_before ))                 |
                              |   [await_approval] ----------------------+
                              |     | approved      | abandon
                              v     v               |
                          [apply_migration]         |
                            | ok        | failed    |
                            v           |           |
                         [verify]       |           |
                            +--------> [report] <---+ -> END
```

Prerequisites: Python 3.13, `pip install -r modules/m08_graph_orchestration/requirements.txt` (only `pydantic` is needed in offline mode). Run every command from the module directory:

```bash
cd modules/m08_graph_orchestration
export M08_LAB_DIR=/tmp/m08_lab     # where the lab keeps its SQLite files
```

The CLI is `labs/hitl_migration.py`. Its sub-commands are `init-db`, `plan`, `status`, `approve`, `reject`, `history`, `resume`, `replay` and `schema`. Global flags go *before* the sub-command: `--live` uses Claude instead of the offline fake, and `-v` shows engine logs.

Two SQLite files are involved, and keeping them separate in your head is the point of the lab:

| File | Role |
|---|---|
| `/tmp/m08_lab/shop.db` | The *target* database being migrated (customers, legacy_points, schema_migrations) |
| `/tmp/m08_lab/migration_checkpoints.db` | The *workflow's* memory: one row per graph step, per run |

Offline mode uses `OfflineMigrationLLM`, a deterministic stand-in for Claude that knows two requests (a loyalty-tier change and an email index). Every output below is exactly what you should see.

## Step 1: Initialize the Target Database

```bash
python labs/hitl_migration.py init-db
python labs/hitl_migration.py schema
```

Expected output:

```text
target db:   /tmp/m08_lab/shop.db (4 customers, legacy_points table)
checkpoints: /tmp/m08_lab/migration_checkpoints.db (reset)
customers: id, email, name, lifetime_value_cents
legacy_points: customer_id, points
schema_migrations: migration_id, statements_sha256, applied_at, applied_by_run
```

`schema_migrations` is how the apply step stays idempotent. Each applied plan records its `migration_id` and a SHA-256 of its statements. `init-db` also resets the checkpoint file, so you can rerun the lab from scratch at any time.

## Step 2: Plan the Migration and Halt at the Gate

Ask the agent for a change that includes a destructive statement:

```bash
python labs/hitl_migration.py plan --run-id mig-001 \
  "Add a loyalty_tier column to customers (gold for lifetime value >= \$1,000) and drop the unused legacy_points table"
```

Expected output:

```text
run_id:      mig-001
status:      interrupted
migration:   0002_loyalty_tier  (plan attempt 1)
  1. ALTER TABLE customers ADD COLUMN loyalty_tier TEXT NOT NULL DEFAULT 'standard'
  2. UPDATE customers SET loyalty_tier = 'gold' WHERE lifetime_value_cents >= 100000
  3. DROP TABLE legacy_points
risk:        high (llm=high, static findings=1)
  ! stmt 3: destructive DROP
halted at:   await_approval -- checkpoint mig-001:0005 saved
next:        approve mig-001 --reviewer <you>
         or  reject mig-001 --reviewer <you> [--feedback '...']
```

What happened, node by node:

1. `inspect_schema` read the live DDL from `shop.db` into state, so the planner is grounded in the real schema, not a guess.
2. `plan_migration` asked the planner (the `StructuredLLM` protocol) for a `MigrationPlan` Pydantic object: id, statements, rollback and rationale.
3. `assess_risk` ran `analyze_sql()`, whose regex rules caught the `DROP`, and asked the model for a `RiskAssessment`. Either one saying "high" makes the run high risk.
4. The router sent the run to `await_approval`, which is in `interrupt_before`. The engine wrote checkpoint `mig-001:0005` with `status=interrupted` and **the process exited**.

Verify that nothing touched the target database yet:

```bash
python labs/hitl_migration.py schema
```

```text
customers: id, email, name, lifetime_value_cents
legacy_points: customer_id, points
schema_migrations: migration_id, statements_sha256, applied_at, applied_by_run
```

## Step 3: Inspect the Paused Run from Another Process

The run now exists only as rows in SQLite. Read it with the CLI:

```bash
python labs/hitl_migration.py status mig-001
```

The output is identical to Step 2, because `status` renders the head checkpoint. Now look at the raw row, the way an approvals dashboard would. Save this as `/tmp/m08_peek.py` and run it with `python /tmp/m08_peek.py`:

```python
import json
import sqlite3

conn = sqlite3.connect("/tmp/m08_lab/migration_checkpoints.db")
row = conn.execute(
    "SELECT checkpoint_id, status, next_node, interrupt_json, values_json FROM checkpoints "
    "WHERE thread_id = 'mig-001' ORDER BY seq DESC LIMIT 1"
).fetchone()
print(row[0], row[1], row[2])
print(row[3])
print(sorted(json.loads(row[4])))
```

Expected output:

```text
mig-001:0005 interrupted await_approval
{"node": "await_approval", "kind": "before", "reason": "approval required before 'await_approval'", "payload": {}}
['audit_log', 'db_path', 'plan', 'plan_attempts', 'request', 'review', 'risk', 'schema_ddl', 'static_findings']
```

That row is the entire run: the plan, the risk analysis, the schema snapshot it was planned against, and the audit log. A dashboard can list pending approvals with `WHERE status = 'interrupted'` against the latest checkpoint of each thread. In production you'd also publish an "approval needed" event at this point (Slack, ticket, email) so humans don't have to poll.

## Step 4: Approve and Resume in a Fresh Process

Days could pass here. Any machine with access to the checkpoint store can resume the run:

```bash
python labs/hitl_migration.py approve mig-001 --reviewer dba-alice
```

Expected output:

```text
run_id:      mig-001
status:      completed
migration:   0002_loyalty_tier  (plan attempt 1)
  1. ALTER TABLE customers ADD COLUMN loyalty_tier TEXT NOT NULL DEFAULT 'standard'
  2. UPDATE customers SET loyalty_tier = 'gold' WHERE lifetime_value_cents >= 100000
  3. DROP TABLE legacy_points
risk:        high (llm=high, static findings=1)
  ! stmt 3: destructive DROP
report:      0002_loyalty_tier: APPLIED and verified
```

`approve` built a *new* engine, loaded head `mig-001:0005`, checked that it's `interrupted` at `await_approval`, and called `graph.resume(run_id, update={"review": {...}})`. That writes an `update` checkpoint recording who approved and when, then runs `await_approval -> apply_migration -> verify -> report`. All three statements ran in a single `BEGIN IMMEDIATE` transaction, and `verify` checked `PRAGMA integrity_check`, foreign keys and that the customer row count didn't change.

Walk the history:

```bash
python labs/hitl_migration.py history mig-001
```

```text
checkpoint     source     node             next             status
mig-001:0001   input      __start__        inspect_schema   pending
mig-001:0002   loop       inspect_schema   plan_migration   pending
mig-001:0003   loop       plan_migration   assess_risk      pending
mig-001:0004   loop       assess_risk      await_approval   pending
mig-001:0005   interrupt  await_approval   await_approval   interrupted
mig-001:0006   update     __update__       await_approval   interrupted
mig-001:0007   loop       await_approval   apply_migration  pending
mig-001:0008   loop       apply_migration  verify           pending
mig-001:0009   loop       verify           report           pending
mig-001:0010   loop       report           -                completed
```

Checkpoints 0005 and 0006 are the HITL boundary. 0005 was written by process #1 when it halted. 0006 was written by process #2 with the human's decision. Both are permanent audit records.

Confirm the schema changed, then try to approve again:

```bash
python labs/hitl_migration.py schema
python labs/hitl_migration.py approve mig-001 --reviewer dba-bob
```

```text
customers: id, email, name, lifetime_value_cents, loyalty_tier
schema_migrations: migration_id, statements_sha256, applied_at, applied_by_run
error: RunNotResumableError: run 'mig-001' already completed
```

The second approval exits with status 2. A completed run can't be resumed, so a double-click can't run the migration twice.

## Step 5: Reject with Feedback and Watch the Cycle

Reset and plan again, then reject with feedback:

```bash
python labs/hitl_migration.py init-db
python labs/hitl_migration.py plan --run-id mig-002 \
  "Add a loyalty_tier column to customers (gold for lifetime value >= \$1,000) and drop the unused legacy_points table"
python labs/hitl_migration.py reject mig-002 --reviewer dba-alice \
  --feedback "Finance still reads legacy_points: keep the data and archive the table instead of dropping it"
```

The `plan` output matches Step 2, with `mig-002` in place of `mig-001`. The `reject` output:

```text
run_id:      mig-002
status:      interrupted
migration:   0002_loyalty_tier_v2  (plan attempt 2)
  1. ALTER TABLE customers ADD COLUMN loyalty_tier TEXT NOT NULL DEFAULT 'standard'
  2. UPDATE customers SET loyalty_tier = 'gold' WHERE lifetime_value_cents >= 100000
  3. ALTER TABLE legacy_points RENAME TO legacy_points_archive
risk:        high (llm=low, static findings=1)
  ! stmt 3: RENAME breaks code that still uses the old name
halted at:   await_approval -- checkpoint mig-002:0010 saved
next:        approve mig-002 --reviewer <you>
         or  reject mig-002 --reviewer <you> [--feedback '...']
```

Two lessons are in this output:

1. **The cycle.** The rejection appended the feedback to the `feedback` channel (an `append_list` reducer), and the router sent the run *back* to `plan_migration`. The revised plan archives instead of dropping. `plan_attempts` went to 2 through its `add_int` reducer. After three attempts the router abandons instead of looping forever.
2. **Defense in depth.** The model rated the revised plan `low`, but the deterministic rule for `RENAME` still forced the gate (`llm=low`, overall `high`). The model can add caution but can never remove a gate.

Approve the revision and look at the history:

```bash
python labs/hitl_migration.py approve mig-002 --reviewer dba-alice
python labs/hitl_migration.py history mig-002
python labs/hitl_migration.py schema
```

```text
run_id:      mig-002
status:      completed
migration:   0002_loyalty_tier_v2  (plan attempt 2)
  1. ALTER TABLE customers ADD COLUMN loyalty_tier TEXT NOT NULL DEFAULT 'standard'
  2. UPDATE customers SET loyalty_tier = 'gold' WHERE lifetime_value_cents >= 100000
  3. ALTER TABLE legacy_points RENAME TO legacy_points_archive
risk:        high (llm=low, static findings=1)
  ! stmt 3: RENAME breaks code that still uses the old name
report:      0002_loyalty_tier_v2: APPLIED and verified
checkpoint     source     node             next             status
mig-002:0001   input      __start__        inspect_schema   pending
mig-002:0002   loop       inspect_schema   plan_migration   pending
mig-002:0003   loop       plan_migration   assess_risk      pending
mig-002:0004   loop       assess_risk      await_approval   pending
mig-002:0005   interrupt  await_approval   await_approval   interrupted
mig-002:0006   update     __update__       await_approval   interrupted
mig-002:0007   loop       await_approval   plan_migration   pending
mig-002:0008   loop       plan_migration   assess_risk      pending
mig-002:0009   loop       assess_risk      await_approval   pending
mig-002:0010   interrupt  await_approval   await_approval   interrupted
mig-002:0011   update     __update__       await_approval   interrupted
mig-002:0012   loop       await_approval   apply_migration  pending
mig-002:0013   loop       apply_migration  verify           pending
mig-002:0014   loop       verify           report           pending
mig-002:0015   loop       report           -                completed
customers: id, email, name, lifetime_value_cents, loyalty_tier
legacy_points_archive: customer_id, points
schema_migrations: migration_id, statements_sha256, applied_at, applied_by_run
```

Checkpoint 0007 is the back-edge (`await_approval -> plan_migration`). This one history records both reviews, both plans and both risk assessments.

## Step 6: The Low-Risk Path and Idempotent Re-Application

A purely additive change skips the gate:

```bash
python labs/hitl_migration.py plan --run-id mig-003 "Add an index on customers email for login lookups"
python labs/hitl_migration.py history mig-003
```

```text
run_id:      mig-003
status:      completed
migration:   0003_customers_email_index  (plan attempt 1)
  1. CREATE INDEX IF NOT EXISTS ix_customers_email ON customers (email)
risk:        low (llm=low, static findings=0)
report:      0003_customers_email_index: APPLIED and verified
checkpoint     source     node             next             status
mig-003:0001   input      __start__        inspect_schema   pending
mig-003:0002   loop       inspect_schema   plan_migration   pending
mig-003:0003   loop       plan_migration   assess_risk      pending
mig-003:0004   loop       assess_risk      apply_migration  pending
mig-003:0005   loop       apply_migration  verify           pending
mig-003:0006   loop       verify           report           pending
mig-003:0007   loop       report           -                completed
```

Now **time-travel**: fork from checkpoint 0004, just before `apply_migration`, and re-execute:

```bash
python labs/hitl_migration.py replay mig-003 mig-003:0004
```

```text
run_id:      mig-003
status:      completed
migration:   0003_customers_email_index  (plan attempt 1)
  1. CREATE INDEX IF NOT EXISTS ix_customers_email ON customers (email)
risk:        low (llm=low, static findings=0)
report:      0003_customers_email_index: ALREADY_APPLIED and verified
```

The apply node ran again, as replay always re-executes side-effecting nodes. It found `0003_customers_email_index` in `schema_migrations` with a matching statement hash and did nothing. That's the same idempotency-key pattern the refund graph uses for payments. Run `history mig-003` again and you'll see a `fork` checkpoint (`mig-003:0008`) whose parent is 0004, followed by the replayed steps. The original branch is untouched.

Finally, see a failure and recovery. The offline planner doesn't know this request:

```bash
python labs/hitl_migration.py plan --run-id mig-004 "Rewrite the orders table as a partitioned table"
python labs/hitl_migration.py status mig-004
```

```text
error: NodeExecutionError: node 'plan_migration' failed in thread 'mig-004': LLMError('offline planner has no canned plan for this request (run with --live and an API key)')
run_id:      mig-004
status:      failed
error:       LLMError: offline planner has no canned plan for this request (run with --live and an API key)
next:        fix the cause, then: resume mig-004  (re-runs 'plan_migration')
```

The run didn't vanish. It's a `failed` checkpoint pointing at `plan_migration`, and `python labs/hitl_migration.py --live resume mig-004` (with a key) would retry exactly that node, with the schema inspection already done.

## Running Live with Claude

With `ANTHROPIC_API_KEY` exported, add `--live` before the sub-command:

```bash
export ANTHROPIC_API_KEY=...        # never hardcode it
python labs/hitl_migration.py init-db
python labs/hitl_migration.py --live plan --run-id live-001 \
  "Add a nullable phone column to customers and backfill it from legacy_points where possible"
python labs/hitl_migration.py --live approve live-001 --reviewer you
```

The planner and risk classifier now call `claude-opus-5-5` through `AnthropicStructuredLLM` (`messages.parse` with `output_format=MigrationPlan` / `RiskAssessment` and `output_config={"effort": "medium"}`). Plans will vary from run to run. That variation is why the static rules and the human gate exist. Expect roughly 1-3K input tokens and a few hundred output tokens per call. At $4 / $20 per million tokens, a plan-plus-assessment costs well under 5 cents.

`--live` matters only for commands that run LLM nodes (`plan`, `reject` with feedback, `resume`, `replay`). `approve` on a gate that leads straight to `apply_migration` makes no LLM calls.

## Debugging Notes

- **`error: ThreadExistsError: thread 'mig-001' already exists`.** Run ids are unique. Use `init-db` to reset everything, or pick a new `--run-id`.
- **`error: NotAwaitingReviewError: run ... is pending at ...`.** You tried to approve a run that isn't parked at the gate, for example after editing state with `update_state(..., as_node=...)`. Check `status` first.
- **`error: RunNotResumableError`.** The run is completed. This is the double-approval guard working as intended.
- **`sqlite3.OperationalError: database is locked`** under heavy parallel use. WAL mode plus a 30 s busy timeout covers normal operation. If you hit it, something is holding a write transaction open. Look for a debugger paused inside `apply_statements`.
- **Approval race.** If two `approve` processes really run at the same instant, one gets `ConcurrentUpdateError` from the checkpointer's compare-and-swap and the migration still runs once. Treat that error as "someone else already handled it" and re-read `status`.
- **See what the engine is doing.** Add `-v` before the sub-command (`python labs/hitl_migration.py -v approve ...`) for INFO-level engine logs: run started/resumed/interrupted, LLM token usage and cost in live mode, and full tracebacks of failed nodes.
- **Expected output differs.** The checkpoint ids depend on the exact step sequence. If your `history` has extra rows, you probably ran a command twice (for example `reject` without `init-db` between scenarios). Everything is deterministic in offline mode, so `init-db` and a rerun should match exactly.
- **Inspect state at any step.** `graph.get_state(run_id, "mig-002:0009").values` in a Python shell (with `src/` on `sys.path`) shows the exact state the gate saw. It's the same data the `history` command summarizes.

Stretch goals: add an `expires_at` to the interrupt payload and a `sweep` command that auto-rejects stale runs. Or add a `--dry-run` approval mode that applies the plan inside a transaction, runs `verify`, and rolls back.
