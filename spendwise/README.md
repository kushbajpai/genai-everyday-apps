# SpendWise 💸

**Paste your bank SMS or e-mails, or snap a receipt. See where your money goes, catch forgotten
subscriptions, and get practical budget tips.**

Most people never open a budgeting app because entering transactions is tedious and bank
exports are painful. But everyone already gets a stream of "Rs.649 debited for NETFLIX" texts
and receipt e-mails. SpendWise turns that mess into a clean ledger:

- **Import anything**: paste 1 or 50 bank SMS, card alerts or e-mails at once, or upload a
  receipt photo. Claude extracts each transaction (date, merchant, amount, currency,
  category, debit/credit) and ignores OTPs, balance alerts and promotions
- **Safe re-imports**: pasting the same messages twice never double-counts
- **Monthly dashboard**: spend by category, top merchants, month-over-month change
- **Subscription radar**: detects weekly, monthly and yearly recurring charges, flags silent
  **price increases**, and predicts the next charge date
- **AI coach**: personalised, number-grounded tips ("Dining is 32% of spending, up from 21%")
- **Human in the loop**: fix any category with one click

## Architecture

```
            ┌─────────────── web (REST + static UI) ───────────────┐
            │ TransactionController   InsightsController   ProblemDetail errors
            └───────────┬──────────────────────────┬───────────────┘
                        ▼                          ▼
                 ImportService               InsightsService
        validate ▸ normalise ▸ dedupe     SpendingAnalytics  SubscriptionDetector
                        │                 (pure, deterministic, unit-tested)
        ┌───────────────┴───── ports ──────────────┴───────────┐
        │ TransactionExtractor               BudgetAdvisor      │
        └───────────────┬──────────────────────────┬───────────┘
                        ▼                          ▼
          ClaudeTransactionExtractor      ClaudeBudgetAdvisor
                        └────────► ClaudeGateway ◄──┘
             structured outputs · effort · refusal fallback · error mapping
```

Design decisions worth calling out:

| Decision | Why |
| --- | --- |
| **Ports & adapters** around the LLM | Business logic never imports the SDK. Tests swap in Mockito mocks; another provider or a local model could be dropped in |
| **Structured outputs** from Java records | `ExtractionResult` / `BudgetInsights` records *are* the JSON schema; the SDK derives and validates it, and returns typed objects |
| **Model output is untrusted input** | Every extracted field is validated (ISO date, plausible range, ISO 4217 currency, positive amount) before it reaches the database; rejects are reported, not silently dropped |
| **Deterministic where possible** | Subscription detection and aggregation are plain statistics (median interval, amount tolerance, overdue check): cheaper, explainable and testable. The LLM handles only what needs language understanding |
| **Privacy by aggregation** | The AI coach receives monthly aggregates and subscriptions, never raw transactions |
| **No DB transaction around LLM calls** | The slow model call runs outside a transaction; only the dedupe-and-save step is transactional (`TransactionTemplate`) |
| **Idempotent imports** | SHA-256 fingerprint of (date, merchant key, amount, currency, type) with a unique index |
| **Testable time** | A `Clock` bean is injected wherever "today" matters |

## Run it

Requires Java 21 and Maven.

```bash
cd spendwise
export ANTHROPIC_API_KEY=sk-ant-...
mvn spring-boot:run            # http://localhost:8080
```

Or with Docker:

```bash
docker build -t spendwise . && docker run -p 8080:8080 -e ANTHROPIC_API_KEY spendwise
```

Data is stored in an embedded H2 database under `./data/`. Swap the datasource for
PostgreSQL in production.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | - | Claude API key |
| `SPENDWISE_MODEL` | `claude-opus-5-5` | Model ID |
| `SPENDWISE_EFFORT` | `medium` | `low` / `medium` / `high` |
| `SPENDWISE_FALLBACKS` | `true` | Server-side refusal fallback |

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/import/text` | `{"text": "..."}` → `{imported, duplicates, rejected}` |
| `POST` | `/api/import/receipt` | multipart `file` (JPEG/PNG/WebP/GIF, ≤ 5 MB) |
| `GET` | `/api/transactions?month=YYYY-MM` | ledger for a month |
| `PATCH` | `/api/transactions/{id}` | `{"category": "DINING"}` |
| `DELETE` | `/api/transactions/{id}` | remove |
| `GET` | `/api/summary?month=YYYY-MM` | category totals, top merchants, MoM change |
| `GET` | `/api/subscriptions` | detected recurring charges |
| `GET` | `/api/insights?month=YYYY-MM` | AI budget tips |
| `GET` | `/actuator/health` | health check |

Errors use RFC 9457 `application/problem+json`, with a `retryable` flag on AI failures.

Example:

```bash
curl -s localhost:8080/api/import/text -H 'Content-Type: application/json' -d '{
  "text": "Rs.649.00 debited from A/c XX1234 on 03-Oct-26 for NETFLIX. Avl bal Rs.12,040\nYour OTP is 482913\nINR 249 spent on HDFC Card at SWIGGY on 2026-10-05"
}'
```

## Tests

```bash
mvn test     # 25 tests: unit tests for the algorithms + full-stack MockMvc tests, no network
```
