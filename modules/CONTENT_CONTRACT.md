# Module Content Contract

Every module lives in `modules/mNN_<slug>/` (NN = two-digit module number) and MUST contain:

```
modules/mNN_<slug>/
  module.json            # metadata (schema below)
  quiz.json              # reinforcement questions (schema below)
  requirements.txt       # extra pip deps for this module only (may be empty)
  lessons/
    01_theory.md         # 1. Conceptual Deep-Dive & Architecture
    02_code.md           # 2. Live Hands-on Code Implementation (block-by-block walkthrough)
    03_lab.md            # 3. Step-by-Step Practical Lab
    04_assignment.md     # 4. Capstone Assignment & Challenge (+ rubric: Pass / Good / Production-Ready)
    05_solution.md       # 5. Benchmark Solution & Test Harness walkthrough
  src/mNN_<slug>/        # importable Python package with ALL runnable code (no placeholders/TODOs)
    __init__.py
    ...
  labs/                  # runnable lab scripts referenced by 03_lab.md (python labs/xxx.py)
  tests/
    conftest.py          # inserts ../src into sys.path
    test_*.py            # pytest suite; MUST pass fully offline with no API key
```

## Markdown rules (the course app parses these)
- Exactly one `# ` H1 per lesson file (the lesson title).
- Each `## ` H2 heading starts a **topic**. The app renders an "Ask a question" tutor
  button and a "Quiz me" button per topic and sends that topic's text to the tutor as
  context — so keep each H2 section self-contained and focused (aim for 4-10 H2s per lesson).
- Use fenced code blocks with a language tag (```python, ```bash, ```text for ASCII diagrams).
- Code shown in 02_code.md / 05_solution.md must be the real code from `src/` (copy it in,
  in blocks, with prose between blocks explaining the design decisions).

## module.json
```json
{
  "id": "m01",
  "number": 1,
  "slug": "m01_token_mechanics",
  "title": "Anatomy of Foundation Models, Token Mechanics & API Interfaces",
  "tier": 1,
  "tier_name": "Foundations & Core GenAI",
  "summary": "2-3 sentence summary",
  "learning_objectives": ["...", "..."],
  "prerequisites": ["m00"],
  "estimated_hours": 6,
  "run_tests": "pytest modules/m01_token_mechanics/tests"
}
```

## quiz.json
```json
{
  "module": "m01",
  "questions": [
    {
      "id": "m01-q01",
      "lesson": "01_theory",
      "topic": "Exact text of the H2 heading this question reinforces",
      "type": "mcq",
      "question": "...",
      "options": ["A", "B", "C", "D"],
      "answer": 2,
      "explanation": "Why the correct option is correct and the distractors are wrong."
    },
    {
      "id": "m01-q02",
      "lesson": "02_code",
      "topic": "...",
      "type": "open",
      "question": "Explain ...",
      "reference_answer": "Model answer used by the AI grader.",
      "rubric": ["key point 1", "key point 2"]
    }
  ]
}
```
At least 2 questions per lesson file and at least 15 total; mix mcq and open.
`topic` must match an H2 heading text exactly.

## LLM provider conventions (all modules)
- Default provider: Anthropic Claude via the official `anthropic` Python SDK (>=1.x),
  model id `claude-opus-5-5`. Credentials come from `ANTHROPIC_API_KEY` (never hardcode).
- Every LLM call goes through a small `typing.Protocol` interface so tests inject a fake/
  scripted model. Tests MUST NOT hit the network.
- Current API facts for `claude-opus-5-5` (do not contradict these in prose or code):
  * Sampling params `temperature`/`top_p`/`top_k` are REJECTED (400) on this model; teach
    decoding math with local simulations and note that older/other models expose them.
  * Thinking: `thinking={"type": "adaptive"}` or omit; depth via `output_config={"effort": "low"|"medium"|"high"|"xhigh"|"max"}` (default medium).
  * No assistant-message prefill (400). Forced `tool_choice` `any`/`tool` returns 400 — use `{"type":"auto"}` + prompt instruction and `strict: true` on tool definitions.
  * Structured outputs: `client.messages.parse(..., output_format=PydanticModel)` or
    `output_config={"format": {"type": "json_schema", "schema": {...}}}`.
  * Response `content` is a list of typed blocks — check `block.type` before reading `.text`.
  * Check `stop_reason` (`end_turn`, `tool_use`, `max_tokens`, `refusal`) before using content.
  * Pricing: $4 / 1M input tokens, $20 / 1M output tokens. Context 1M tokens, 128K max output.
  * Raw HTTP: `POST https://api.anthropic.com/v1/messages`, headers `x-api-key`,
    `anthropic-version: 2023-06-01`, `content-type: application/json`.
  * Token counting: `POST /v1/messages/count_tokens` (exact); Claude's tokenizer is not public,
    so local tokenizers (tiktoken etc.) are estimates.
- No LangChain unless the module spec explicitly allows a framework.
