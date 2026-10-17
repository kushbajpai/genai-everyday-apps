# Assignment: Build a Context-Budgeting Middleware (TokenBudgetManager)

Your team runs a support agent on `claude-opus-5-5`. Conversations grow for hours. Agents call tools dozens of times, and each `tool_result` can carry kilobytes of JSON. Last week three incidents hit production: a request exceeded the context window and failed with a 400, a pruning script cut an assistant `tool_use` from its `tool_result` (another 400), and a "quick fix" that truncated the oldest text first ate the end of the system prompt, so the agent stopped returning JSON. You are asked to build the middleware that makes all three impossible.

## Problem Statement

Build `TokenBudgetManager`: a pure, synchronous component that sits between the conversation store and the API client. It takes a system prompt, optional tool definitions and the full message list, and returns a request-ready message list that is **guaranteed** to fit the context window, together with a ledger explaining every token.

```text
conversation store ──► TokenBudgetManager.fit(request) ──► API client ──► /v1/messages
                         │
                         ├─ fixed costs:  system + tools            (never cut)
                         ├─ reserves:     max_output + json_overhead + safety margin
                         ├─ history:      newest units first, until the budget is spent
                         └─ ledger:       where every token of the window went
```

You may use the module's `Tokenizer` protocol and `messages.py` models. You must not call the network in `fit()`: exact counting is a separate, optional pre-step.

## Functional Requirements

1. **Typed I/O.** `fit(BudgetRequest) -> BudgetResult`. `BudgetConfig`, `BudgetRequest`, `BudgetResult` and `BudgetLedger` are Pydantic v2 models. Invalid configuration (for example, reserves that alone exceed the window) is rejected when the config is constructed.
2. **Reserved budget.** Compute
   `history_budget = W − max_output_tokens − json_overhead_tokens − ⌈W · safety_margin_ratio⌉ − system_tokens − tools_tokens`.
   Every reserve is subtracted before any history is admitted.
3. **Zero-loss system prompt.** The system prompt (a string or a list of text blocks) and the tool definitions are returned unchanged. If they do not fit with the reserves, raise `SystemPromptOverflowError` carrying the numbers. Never truncate them.
4. **Recency-first pruning.** Keep a contiguous *suffix* of the conversation. Walk from newest to oldest, admitting whole units while they fit. Never skip a large unit to admit an older, smaller one.
5. **Atomic tool pairs.** An assistant message containing `tool_use` blocks and the following user message containing the matching `tool_result` blocks form one unit, kept or dropped together.
6. **Valid shape.** The output must start with a `user` message and end with the original final `user` message. If the kept suffix would start with an assistant message, first advance to the next plain user turn. If none exists (an agent loop in progress), insert a configurable user **elision notice** and budget its tokens.
7. **Mandatory newest unit.** The final unit is always kept. If it alone does not fit: with `oversized_turn_policy="error"` (the default), raise `OversizedTurnError(required, available)`; with `"truncate"`, shrink its largest text payloads with a head + marker + tail strategy until it fits, or raise if impossible.
8. **Optional pinned first turn.** With `pin_first_user_turn=True`, the first user message (often the task statement) is always kept ahead of the suffix.
9. **Input validation.** Reject empty lists, conversations that do not start and end with `user`, `tool_use` blocks not answered by the immediately following message, orphan `tool_result` blocks, and `tool_use` blocks in user messages, all with `InvalidConversationError`.
10. **Ledger and telemetry.** Report the reserves, system/tools tokens, history budget, history tokens before and after, dropped message/unit counts, whether an elision notice or truncation happened, and `elapsed_ms`. Log one `INFO` line when anything was dropped.

## Constraints

- **Performance:** `fit()` must run in **under 2 ms** (median, warm token cache) for a 240-message conversation on a laptop-class CPU. Token counting must be cached per string, so steady-state cost is a linear scan.
- **Determinism:** the same input always produces the same output. Tool inputs are serialized canonically (sorted keys) before counting.
- **Immutability:** never mutate the caller's message objects or list.
- **Estimator honesty:** local counts are estimates of Claude's tokenizer. Support an `estimate_multiplier` and a `safety_margin_ratio`, and document how to calibrate them against `POST /v1/messages/count_tokens`.
- **No network, no global state** in `fit()`. Python 3.13, type hints throughout, `logging` (no `print`).

## Edge Cases You Must Handle

| Case | Required behavior |
|---|---|
| Empty message list | `InvalidConversationError` |
| History fits exactly (`headroom == 0`) | Nothing dropped |
| History is one token over | Drop the oldest unit, then repair the boundary |
| System + reserves exceed the window | `SystemPromptOverflowError`; system untouched |
| Single newest turn larger than the budget | `OversizedTurnError` (`error` policy) or truncation (`truncate` policy) |
| Final message is a `tool_result` (agent loop) | Pair kept intact; elision notice inserted if older context was dropped |
| `tool_use` with no `tool_result` after it | `InvalidConversationError` |
| `tool_result` with no preceding `tool_use` | `InvalidConversationError` |
| Pruning would leave an assistant message first | Advance to the next user turn, or insert the notice |
| Pinned first turn | Always present at index 0 |
| Multiple `tool_use` blocks in one assistant message | All results must be in the next user message; the unit is atomic |
| Non-ASCII content (CJK, emoji) | Counted by the tokenizer, never by `len()` |

## Deliverables

1. `src/m01_token_mechanics/budget.py` with `TokenBudgetManager`, its config, request, result and ledger models, and the error hierarchy.
2. `tests/test_m01_budget.py`, a pytest suite that runs offline in under 1 second and covers every edge case above, including the latency benchmark.
3. A short design note (docstring or PR description) explaining the unit model, the boundary-repair rule and how to calibrate the margin.

Starter skeleton (the signatures the tests expect):

```python
class TokenBudgetManager:
    def __init__(self, tokenizer: Tokenizer, config: BudgetConfig | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None: ...

    def fit(self, request: BudgetRequest) -> BudgetResult: ...
```

Verify against the benchmark harness:

```bash
cd /path/to/repo
python -m pytest modules/m01_token_mechanics/tests/test_m01_budget.py -q
python modules/m01_token_mechanics/labs/budget_demo.py --window 1200
```

## Grading Rubric

| Criterion | Pass | Good | Production-Ready |
|---|---|---|---|
| **Budget math** | Subtracts output reserve and system prompt; history fits | All reserves (output, JSON, margin, tools) in a ledger whose numbers add up | Ledger exposed to telemetry; `estimate_multiplier` calibrated from `count_tokens` samples and documented |
| **System prompt safety** | System prompt never truncated | Explicit `SystemPromptOverflowError` with token numbers | Proven zero-loss (identity returned), tools treated as fixed cost, test asserts both |
| **Tool pair integrity** | No orphan `tool_result` in common cases | Units model makes orphans impossible; validation rejects malformed input | Property-style test across many window sizes; multi-tool messages; agent-loop tail with elision notice |
| **Conversation shape** | Ends with the last user message | Always starts with `user` | Boundary repair prefers real user turns over synthetic notices; pinned first turn supported |
| **Oversized turns** | Raises some error | `OversizedTurnError(required, available)` | Configurable truncation (head + marker + tail) that re-measures after splicing and fails if still too big |
| **Performance** | Under 20 ms | Under 2 ms median on a warm cache | Under 2 ms with a benchmark test in CI; per-string count cache; no per-call Pydantic churn in hot loops |
| **Code quality** | Type hints, runs | Pydantic models, specific exceptions, logging | Immutable inputs, injected clock/tokenizer, deterministic canonical JSON, docstrings explaining invariants |
| **Tests** | Happy path + one overflow | All edge-case table rows covered | Exact-boundary tests (fits / one over), latency benchmark, truncation policy, invalid-input matrix, runs offline < 1 s |

## Hints and Common Mistakes

- **Prune units, not messages.** Build the unit list once, `(start, end, tokens, starts_with_user)`, and every later decision becomes index arithmetic.
- **Don't count with `len(text) / 4`.** The lab showed CJK at 0.33 chars/token on the fallback tokenizer. A character heuristic under-counts such text by roughly 12 times.
- **Cache counts by string, not by message id.** `id()` values are reused after garbage collection. Strings are hashable, cache their own hash, and repeat across calls.
- **Re-measure after truncation.** Splicing `head + marker + tail` re-tokenizes the junction, and the result can be a token or two over target. Loop until it fits.
- **Margins are not optional.** A local tokenizer can be 10 to 30% off on code and non-Latin text. Set `safety_margin_ratio` from measured error, not from hope.
- **The elision notice costs tokens too.** Budget it before inserting it, and drop one more unit if it does not fit.
