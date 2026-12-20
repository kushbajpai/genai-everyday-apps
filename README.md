# genai-everyday-apps: GenAI apps for everyday problems

Production-minded apps that use Claude to solve problems people have every day, built for
India (amounts in ₹). Two run as servers (Python and Java); four run directly in Claude.

## Live Claude apps

Open a link and use the app inside Claude: no install, no server and no API key, because each
page calls Claude on the viewer's own account. Progress is saved privately per user.

| App | What it does | Open in Claude | Source |
| --- | --- | --- | --- |
| **Daily Sharpen** | Daily self-improvement: a DSA and system design mastery coach with spaced repetition and an editable syllabus, lessons and quizzes on your topics, work and vibe coding tips, seven adaptive brain games, AI research papers you can summarise, and a streak | [▶ Open Daily Sharpen](https://claude.ai/artifact/NmbTJgtpmCjuZs9CN1e9AB) | [`dailysharpen.html`](claude-apps/dailysharpen.html) |
| **Interview Ready** | Paste a job description; practise five tailored interview questions a day with graded feedback, track skill readiness and run a mock interview | [▶ Open Interview Ready](https://claude.ai/artifact/43pCxDzKcUrRvFZShsML24) | [`interviewready.html`](claude-apps/interviewready.html) |
| **LetterSense** | Paste or photograph a bill, notice or message; get it in plain words with amounts, deadlines, next steps and a scam check | [▶ Open LetterSense](https://claude.ai/artifact/Qrevx55WEXj6pcGBGjKWqn) | [`lettersense.html`](claude-apps/lettersense.html) |
| **SpendWise** | Paste bank SMS, UPI alerts or e-mails, or a bill photo; see spending by category, catch recurring subscriptions and EMIs, get budget tips | [▶ Open SpendWise](https://claude.ai/artifact/F2aVf96zSkhkUMS1kcMQaJ) | [`spendwise.html`](claude-apps/spendwise.html) |

> The links open for people the apps are shared with in Claude. Browser tests for these
> pages live in [`claude-apps/tests/`](claude-apps/tests/).

## Server apps

| App | Problem | Stack | GenAI techniques | Try it in Claude |
| --- | --- | --- | --- | --- |
| [**LetterSense**](lettersense/) | "I got a confusing bill / notice / text. What does it mean, what do I owe, by when, and is it a scam?" | Python 3.11+, FastAPI, Pydantic, pytest, mypy (strict), ruff | Multimodal input (PDF, photo, text), structured outputs, multi-turn Q&A with prompt caching, LLM + rule-engine ensemble | [▶ Open](https://claude.ai/artifact/Qrevx55WEXj6pcGBGjKWqn) |
| [**SpendWise**](spendwise/) | "Where does my money go, and which subscriptions am I still paying for?" | Java 21, Spring Boot 3.5, JPA/H2, JUnit 5, MockMvc | Information extraction from messy SMS/e-mail/receipts into typed records, aggregate-only AI coaching, deterministic analytics beside the LLM | [▶ Open](https://claude.ai/artifact/F2aVf96zSkhkUMS1kcMQaJ) |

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
