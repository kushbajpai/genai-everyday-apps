# playground: GenAI apps for everyday problems

Two small, production-minded apps that use Claude to solve problems ordinary people
have every week. One is in Python, one in Java.

| App | Problem | Stack | GenAI techniques |
| --- | --- | --- | --- |
| [**LetterSense**](lettersense/) | "I got a confusing bill / notice / text. What does it mean, what do I owe, by when, and is it a scam?" | Python 3.11+, FastAPI, Pydantic, pytest, mypy (strict), ruff | Multimodal input (PDF, photo, text), structured outputs, multi-turn Q&A with prompt caching, LLM + rule-engine ensemble |
| [**SpendWise**](spendwise/) | "Where does my money go, and which subscriptions am I still paying for?" | Java 21, Spring Boot 3.5, JPA/H2, JUnit 5, MockMvc | Information extraction from messy SMS/e-mail/receipts into typed records, aggregate-only AI coaching, deterministic analytics beside the LLM |

## Try them in Claude

These apps also run as Claude Artifacts: no server or API key needed, since each page calls
Claude on the viewer's own account. Source: [`claude-apps/`](claude-apps/).

- **LetterSense**: https://claude.ai/artifact/Qrevx55WEXj6pcGBGjKWqn
- **SpendWise**: https://claude.ai/artifact/F2aVf96zSkhkUMS1kcMQaJ (each viewer's ledger is saved privately to their account)
- **Daily Sharpen**: https://claude.ai/artifact/NmbTJgtpmCjuZs9CN1e9AB (DSA and system design mastery coach with spaced repetition, lessons and quizzes on your chosen topics, work and vibe coding tips, seven adaptive brain games, AI papers you can search and summarise, streak)
- **Interview Ready**: https://claude.ai/artifact/43pCxDzKcUrRvFZShsML24 (job-description-driven daily interview practice with graded answers, skill readiness and a mock interview)

## Shared engineering principles

- **LLM behind a port.** Business logic depends on an interface, not on the SDK, so every
  test suite runs offline in seconds with fakes/mocks
- **Typed, schema-constrained output.** Pydantic models and Java records are the JSON
  schema; no regex-parsing of prose
- **Treat model output as untrusted.** Validate, normalise and bound every field; report
  rejects
- **Deterministic code where it's enough.** Scam rules, subscription detection, analytics
  and calendar export are plain code: explainable, cheap and unit-tested
- **Graceful failure.** Typed SDK errors, `refusal` / `max_tokens` stop reasons and
  rate limits map to clear user-facing messages; server-side refusal fallback is on by default
- **Privacy.** LetterSense never writes documents to disk; SpendWise sends only aggregates
  to the AI coach
- **Shippable.** Dockerfiles, health checks, env-based config and CI for both apps

## Quick start

```bash
export ANTHROPIC_API_KEY=sk-ant-...

# LetterSense (Python)
cd lettersense && pip install -e ".[dev]" && lettersense serve     # :8000

# SpendWise (Java)
cd spendwise && mvn spring-boot:run                                 # :8080
```

CI (`.github/workflows/ci.yml`) runs lint, type-check and tests for both apps.
