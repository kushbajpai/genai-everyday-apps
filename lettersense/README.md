# LetterSense 📄

**Understand any confusing letter, bill or notice in plain language.**

Most people regularly get documents they can't fully understand: an electricity bill with
an unexpected charge, a tax notice, an insurance renewal, a hospital invoice, or a
"your account is suspended" text that might be a scam. LetterSense reads the document
(PDF, phone photo, or text) and tells you:

- **What it is and what it means**, in 3–5 jargon-free sentences
- **How much money** is involved and **by when**
- **What to do next**, as prioritised steps
- **Whether it looks like a scam**, with specific red flags
- **Questions to ask the sender**, plus follow-up Q&A ("Can I pay in instalments?")
- **One-click calendar export** (`.ics`) of deadlines, with a 3-day reminder for hard ones

## How it works

```
 upload ──► Document ──► Claude (structured output: LetterAnalysis schema)
                                │
                                ▼
            rule-based scam heuristics ──► merge (risk never lowered)
                                │
                                ▼
          in-memory session (TTL) ──► follow-up Q&A (document prompt-cached)
                                └────► deadlines ──► RFC 5545 .ics
```

| Concern | Approach |
| --- | --- |
| Reliable output | [Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs): the Pydantic model `LetterAnalysis` *is* the JSON schema, so responses are validated typed objects, not parsed prose |
| Don't blindly trust the LLM | A deterministic scam-rule engine runs on text input; the final risk is the **max** of model and rules |
| Cost | Follow-up questions mark the document block with `cache_control`, so repeated questions reuse the cached prefix; history is append-only to keep the cache valid |
| Privacy | Nothing touches disk. Sessions live in memory with a 30-min TTL and a size bound |
| Resilience | Typed SDK exceptions map to user-safe messages; `refusal` / `max_tokens` stop reasons are handled; server-side refusal fallback is on by default |
| Testability | The Claude client is injected; tests use a fake client, so the suite runs offline in < 1s |

## Run it

```bash
cd lettersense
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...

lettersense serve                    # web app on http://127.0.0.1:8000
lettersense analyze bill.pdf --ics deadlines.ics --chat   # CLI
```

Or with Docker:

```bash
docker build -t lettersense . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY lettersense
```

Configuration (environment variables):

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | - | Claude API key |
| `LETTERSENSE_MODEL` | `claude-opus-5-5` | Model ID |
| `LETTERSENSE_EFFORT` | `medium` | `low` / `medium` / `high` - trade depth for cost and speed |
| `LETTERSENSE_FALLBACKS` | `1` | Server-side refusal fallback (`0` to disable) |

## API

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/analyze` | multipart `file` → `{session_id, analysis}` |
| `POST` | `/api/ask` | `{session_id, question}` → `{answer}` |
| `GET` | `/api/calendar/{session_id}` | deadlines as `text/calendar` |
| `GET` | `/healthz` | liveness |

Interactive docs at `/docs` (OpenAPI).

## Development

```bash
pytest          # 23 tests, offline
ruff check . && ruff format --check .
mypy            # strict mode
```

## Project layout

```
src/lettersense/
  models.py     Pydantic domain models = the LLM output schema
  analyzer.py   Claude calls: analyse (structured) and ask (multi-turn, cached)
  documents.py  file validation → API content blocks (PDF / image / text)
  scam.py       deterministic red-flag rules + merge policy
  ics.py        RFC 5545 calendar export (escaping, line folding, alarms)
  sessions.py   TTL + bounded in-memory session store
  api.py        FastAPI app (dependency-injected analyzer)
  cli.py        command-line interface
  static/       single-page UI (vanilla JS, no build step)
```

> LetterSense explains documents; it is not legal, medical or financial advice.
> Always verify important information with the sender through an official channel.
