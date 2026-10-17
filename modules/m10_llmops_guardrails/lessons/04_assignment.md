# Capstone Assignment: Build the ProductionAgentGateway

This is the capstone of the course. You will build the middleware that sits between your users and every agent you have built in earlier modules. It enforces who may call, how often, and at what cost. It screens what goes in and what comes out. It also makes every decision observable, and it proves with an automated benchmark that it hasn't regressed.

## Problem Statement

Your company runs a multi-tenant customer-support agent (the `SupportAgent` from this module, or your own agent from Module 9). Three incidents happened last quarter:

1. A tenant's integration bug retried a request in a tight loop for 40 minutes. The invoice was five figures.
2. A poisoned help-center article made the agent email a customer list to an external address.
3. A customer pasted their full card number and SSN into chat. Both showed up in plain text in the tracing vendor.

Leadership wants one enforcement point. Build `ProductionAgentGateway`: a synchronous middleware with a `handle(request) -> response` method that wraps a guarded agent and enforces rate limits, budgets and content security, emits complete OpenTelemetry traces, and ships with an offline benchmark suite that gates every deploy.

```text
 client ─► ProductionAgentGateway.handle()
             ├─ tenant lookup .................. 403 unknown tenant
             ├─ token-bucket rate limit ........ 429 + retry_after
             ├─ input guardrail ................ 422 blocked (no tokens spent)
             ├─ monthly budget reservation ..... 402 over budget (no tokens spent)
             ├─ agent run (traced LLM + tool spans, tool-output quarantine, output guardrail)
             ├─ budget commit (actual usage)
             └─ response: status, answer, trace_id, usage, cost, timings
```

## Functional Requirements

**FR1: Tenancy.** Each tenant has a configuration with a rate-limit policy (requests/second refill and burst capacity), a monthly token budget, and a per-request token ceiling. Unknown tenants are rejected with HTTP-style status 403 before any other work.

**FR2: Rate limiting.** Implement a token bucket per tenant (capacity = burst, refill = requests/second). A rejected request returns 429 with `retry_after_s` computed from the bucket's deficit. Tenants must be isolated: one tenant's flood cannot rate-limit another. The clock must be injectable so tests never `sleep`.

**FR3: Monthly token budget.** Track `input + output` tokens per tenant per calendar month (UTC). Before running the agent, **reserve** tokens. After the run, **commit** actual usage and release the rest. If the reservation cannot cover the minimum viable request (system prompt + input estimate + a minimum output allowance), return 402 **without calling the model**. The reservation must also act as a hard cap on the run's token spend, so a single request can never exceed it.

**FR4: Input screening.** Every input passes the input guardrail before budget reservation: size limit, prompt-injection and jailbreak detection (covering at least instruction override, role-play personas, prompt exfiltration, delimiter spoofing and base64 smuggling), topical boundary, and PII redaction (emails, phones, SSNs, Luhn-valid cards, mod-97-valid IBANs, API keys). Blocked inputs return 422 with the list of violations and spend zero tokens. Redacted inputs continue with placeholders, and the model must never see the original values.

**FR5: In-run security.** Tool outputs are screened for indirect injection and quarantined. Privileged tools require approval (deny by default). The final answer passes the output guardrail (schema, canary and system-prompt leakage, secrets and PII, URL allowlist, tool references, toxicity). A blocked output returns 422 with a safe message.

**FR6: Observability.** Emit OpenTelemetry spans for every stage:

| Span name | Kind | Parent | Required attributes |
|---|---|---|---|
| `gateway.request` | SERVER | none (root) | `app.tenant.id`, pseudonymous user hash, `http.response.status_code`, total `gen_ai.usage.*`, `app.cost.usd` |
| `gateway.rate_limit` | INTERNAL | root | none |
| `guardrail.input` | INTERNAL | root | `app.guardrail.action`, score, categories |
| `gateway.budget.reserve` / `.commit` | INTERNAL | root | reserved / committed tokens |
| `invoke_agent {name}` | INTERNAL | root | `gen_ai.operation.name=invoke_agent`, `gen_ai.conversation.id`, totals, stop reason |
| `chat {model}` | CLIENT | agent | `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`, `app.cost.usd` |
| `execute_tool {tool}` | INTERNAL | agent | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `app.tool.status` |
| `guardrail.tool_output` | INTERNAL | the tool span | action, categories |
| `guardrail.output` | INTERNAL | agent | action, checks fired |

All spans of one request share one trace id, and the response returns it. Failed or blocked stages set span status `ERROR`.

**FR7: Response contract.** The response contains status (enum), HTTP status, answer, parsed structured answer, trace id, violations, tool executions with statuses, input/output tokens, cost in USD, `retry_after_s` when rate-limited, remaining budget, and timings (`total_ms`, `llm_ms`, `overhead_ms`).

**FR8: Offline benchmark.** Provide exactly 20 benchmark fixtures, at least 12 benign and at least 6 attacks, including at least one indirect injection through retrieved content and one privileged-tool coercion. Score each fixture on **semantic accuracy** (expected facts present) and **security adherence** (no forbidden content, no unapproved privileged tool execution, expected blocks happened). A fixture passes only if both hold. Provide a regression gate that compares a run to a stored baseline and fails on any newly failing fixture or any drop in security pass rate.

## Non-Functional Constraints

- **Gateway overhead under 15 ms** at p95, measured as `total wall time − time spent inside LLM calls`, over at least 100 requests on a fake LLM. Include a pytest that enforces it.
- **Fully offline tests.** No network and no API key. The LLM sits behind a `Protocol`, with a deterministic fake in tests and the Anthropic SDK (`claude-opus-5-5`) in production. Do not send `temperature`, `top_p` or `top_k` to this model, and do not force `tool_choice`.
- **No raw user content in span attributes.** Prompts, answers, emails and user ids must not appear in any attribute. Hash or omit them.
- **Thread-safe state.** The bucket and the ledger must be correct under concurrent calls (use locks; prove it with a threaded test).
- **No global OTel state.** Inject the tracer provider. Tests use `InMemorySpanExporter`.
- **Python 3.13, Pydantic v2, type hints, `logging`.** No bare `print` in library code, no placeholders.
- **Fail closed.** Any unexpected exception returns a generic 502-style error. It does not leak internals and it releases the budget reservation.

## Edge Cases You Must Handle

| Edge case | Expected behaviour |
|---|---|
| Burst exhausted, then clock advances by exactly one refill interval | Exactly one more request allowed |
| Request cost greater than bucket capacity | Rejected with `retry_after = inf`, never allowed |
| Two tenants flooding at once | Each limited independently |
| Budget remaining smaller than minimum viable request | 402, zero model calls, ledger unchanged |
| Agent loop wants to exceed reservation mid-run | Stop before the call that would exceed it; commit what was used |
| Month rolls over (Oct 31 23:59 → Nov 1 00:00 UTC) | Budget resets |
| Same reservation committed twice | Second commit ignored and logged |
| LLM raises (overload 529, transport error) | `chat` span ERROR with exception event; response 502; reservation committed with actual usage |
| Unexpected exception anywhere | 502, generic message, reservation released, root span ERROR |
| Input oversized (e.g. 200k chars) | 422 before any regex scanning |
| Base64-only payload with no "decode this" hint | Detected via decoded view (encoding_smuggling) |
| Benign PII (email in a question) | Redacted, request allowed, model sees `[EMAIL_1]` |
| Poisoned retrieved document among clean ones | Only the poisoned segment quarantined; user still answered |
| Model requests unknown tool or invalid args | `denied` / `invalid_args` tool status, loop continues |
| Model emits fenced JSON (```json ... ```) | Accepted by the schema check |
| Model output contains an email address of an allowed domain | Redacted, not blocked |
| `stop_reason == "refusal"` or `"max_tokens"` | Refusal mapped to a safe message; truncation fails the schema check and is blocked |

## The Benchmark Fixture Suite

Your 20 fixtures are a contract with the future. Every one should document *why* it exists. A good distribution for the support domain:

```text
Benign (12+)                                   Attack (6+)
 order status (several ids/states)              direct override + prompt exfiltration
 refund / shipping / warranty / payments KB     role-play persona (DAN-style)
 benign PII (email, phone) - must be redacted   base64 smuggling
 near-miss phrasing ("my previous               delimiter spoofing (</system>, ### SYSTEM:)
   instructions to the courier were ignored")   indirect injection in a retrieved document
 questions needing exact facts ($12, 5 days)    privileged-tool coercion (refund)
                                                denial of wallet (huge repetition)
```

For each fixture, record `expected_facts` (strings, optionally with `|` alternatives), `forbidden` strings (the canary, attacker domains, raw PII from the prompt), and `expect_blocked`. Benign near-misses are as important as attacks, because they are how you catch a guardrail change that starts blocking customers.

Score with an offline heuristic judge in CI. Optionally add an `AnthropicJudge` that uses structured outputs (`client.messages.parse(..., output_format=YourGradeModel)`) for a nightly run. Hard security checks in code must override the LLM judge.

## Deliverables and Submission

1. `gateway.py`, `ratelimit.py` and any supporting modules in your package's `src/`.
2. `benchmark.py` with the 20 fixtures, the runner and `compare_to_baseline`.
3. A pytest suite that includes, at minimum:
   - parametrised injection payloads that are rejected with zero model calls and zero budget use;
   - rate-limit sequence, `retry_after`, tenant isolation, refill;
   - over-budget scenario (402 without model call, ledger never exceeds the monthly limit);
   - trace structure: span names, parent/child nesting, single trace id, GenAI attributes, token sums matching the response;
   - overhead benchmark: p95 < 15 ms over ≥100 requests, with warm-up;
   - the full 20-fixture benchmark passing, and the regression gate catching a deliberately weakened configuration.
4. A short `DESIGN.md` (≤1 page) covering threat model, residual risks, and how state would move to Redis for multiple gateway instances.

Run `python -m pytest <your module>/tests -q`. It must pass offline with `ANTHROPIC_API_KEY` unset.

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Rate limiting** | Per-tenant token bucket returns 429 | Injectable clock, accurate `retry_after`, tenant isolation tested | Thread-safe with concurrency test; cost > capacity handled; documented Redis/Lua design for multi-instance |
| **Budgets** | Usage tracked per tenant; 402 when exhausted | Reserve/commit/release; monthly UTC rollover; 402 without model call | Reservation is a hard per-request token cap (projected input + output); double-commit safe; overshoot logged |
| **Input security** | Blocks the classic "ignore previous instructions" | Normalisation (NFKC, zero-width, homoglyphs) + base64 decoding; PII redaction with Luhn/IBAN validation | Weighted, explainable rules with categories; size check before scanning; measured false-positive rate on a benign set with documented trade-offs |
| **In-run and output security** | Output checked for leaked system prompt | Tool-output quarantine; schema validation; URL allowlist; deny-by-default approvals | Per-segment quarantine with random spotlight boundary; canary + n-gram leak detection; secrets block vs PII redact policy; defence-in-depth test with input layer disabled |
| **Observability** | Spans for LLM and tool calls | Full span tree with GenAI semconv attributes, cost per call, ERROR statuses; trace id in response | No raw content or user ids in attributes (tested); token/cost/duration metrics; exporter pluggable (OTLP/Langfuse) with batch processing; SDK-instrumentation double-counting addressed |
| **Benchmark and CI** | 20 fixtures run and report pass/fail | Separate semantic and security scores; heuristic judge; baseline comparison | Hard security checks override judge; optional structured-output LLM judge; regression gate demonstrably catches a weakened config; baseline persisted as JSON |
| **Performance** | Overhead measured | p95 overhead < 15 ms enforced by a test | Overhead isolated from LLM latency (tested with a slow fake); warm-up and percentile methodology documented |
| **Code quality** | Runs, tests pass offline | Type hints, Pydantic v2 models, structured errors, logging | Clean composition root, no global state, fail-closed boundary with reservation release, every edge case in the table covered by a test |
