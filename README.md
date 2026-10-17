# Full-Stack Generative AI & Autonomous Agent Systems

An industry-grade course for senior software engineers moving into AI engineering, plus a
local **course app** with a per-topic AI tutor and reinforcement quizzes.

Every module ships five lessons, runnable code and a test harness:

1. **Conceptual Deep-Dive & Architecture** — math, control/data flows, ASCII diagrams, naive vs. production
2. **Hands-on Code Implementation** — production Python (type hints, Pydantic v2, logging), walked through block by block
3. **Practical Lab** — terminal/notebook walkthrough with sample inputs, expected output and debugging notes
4. **Capstone Assignment** — enterprise problem, requirements, constraints, edge cases, Pass / Good / Production-Ready rubric
5. **Benchmark Solution & Test Harness** — full solution plus a `pytest` suite that runs offline

## Curriculum

```text
Module 1 -> Module 2 -> Module 3            Tier 1: Foundations & Core GenAI
    |
Module 4 -> Module 5 -> Module 6            Tier 2: Advanced Context & Agentic Fundamentals
    |
Module 7 -> Module 8 -> Module 9 -> Module 10  Tier 3: Multi-Agent Systems & Production LLMOps
```

| # | Module | Capstone |
|---|--------|----------|
| 1 | Anatomy of Foundation Models, Token Mechanics & API Interfaces | `TokenBudgetManager` |
| 2 | Prompt Engineering as Software Design & Deterministic Structured Outputs | `ResilientDataExtractor` |
| 3 | High-Dimensional Embeddings & Native Vector Search | `HybridSearchEngine` |
| 4 | Enterprise RAG & Ragas Triangulation | `EnterpriseRAGPipeline` |
| 5 | Native Tool Calling & The ReAct Loop | `ResilientToolAgent` |
| 6 | Agent State Management, Short/Long-Term Memory & Compaction | `AgentMemoryVault` |
| 7 | Autonomous Agent Design Patterns: Planning, Reflection & Sub-Tasks | `AutonomousResearchAnalyst` |
| 8 | Graph-Based Agent Orchestration, State Machines & Human-in-the-Loop | `CustomerRefundGraph` |
| 9 | Multi-Agent Collaboration Systems & Model Context Protocol (MCP) | `SoftwareBugTriager` |
| 10 | Production LLMOps, Security Guardrails & Agent Observability | `ProductionAgentGateway` |

Module content lives in `modules/mNN_<slug>/` — layout rules in
[`modules/CONTENT_CONTRACT.md`](modules/CONTENT_CONTRACT.md).

## Quick start

```bash
python -m pip install -r requirements.txt
# optional: every module's extra dependencies
for f in modules/*/requirements.txt; do python -m pip install -r "$f"; done

export ANTHROPIC_API_KEY=sk-ant-...   # optional — enables the AI tutor
python -m course_app                  # http://127.0.0.1:8000
```

## Cloud app on claude.ai

The same course runs as a hosted claude.ai artifact: nothing to install, the tutor and AI drills run
on the viewer's own Claude account (each viewer approves this once), and progress stays in the browser.

- Source: `cloud_app/index.html` + generated `cloud_app/data/*.json`
- Rebuild the data after editing any module: `python -m course_app.export_cloud`
- Republish by publishing `cloud_app/index.html` with the `data/` files and `capabilities: {sample: {}}`

## The course app

| Ask the tutor (per topic) | Reinforce (per topic) |
|---|---|
| ![Tutor](docs/tutor.png) | ![Quiz](docs/quiz.png) |


- **Roadmap & lessons** — tiers, modules, the five lessons per module, rendered with syntax highlighting.
- **💬 Ask (per topic)** — every H2 topic has an *Ask* button that opens a tutor chat grounded in that
  topic's text. Answers stream from Claude (`claude-opus-5-5`, adaptive thinking, prompt-cached topic
  context). Conversations are kept per topic in your browser.
- **🧠 Reinforce (per topic)** — curated MCQ and open questions from each module's `quiz.json`;
  *New AI question* generates fresh scenario questions for the topic; open answers are graded by the AI
  against a rubric (score, missing points, reference answer).
- **Progress** — mark topics as understood; progress is tracked per module and overall (stored locally).
- **Offline mode** — with no Anthropic credentials the app still works: the tutor answers with the most
  relevant course passages (BM25) and open answers are graded by rubric coverage.

Environment knobs: `COURSE_TUTOR_MODE=auto|claude|offline`, `COURSE_TUTOR_MODEL`, `COURSE_TUTOR_EFFORT`.

### Terminal & Claude Code

```bash
python -m course_app list                                   # outline with topic ids
python -m course_app ask m03 "Why does RRF use 1/(k+rank)?" --topic <topic-id>
```

In Claude Code, the bundled skill answers course questions, quizzes you and grades answers:

```text
/course-tutor m05 why do identical repeated tool calls indicate a loop?
```

## Tests

```bash
python -m pytest                                  # app + all 10 modules: 946 tests, offline, no API key
python -m pytest modules/m03_vector_search/tests  # one module
```
