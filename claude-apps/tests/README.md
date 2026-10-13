# Browser tests for the Claude apps

`mock.js` fakes the Claude Artifact runtime (`window.claude`: sample, db, user, mcp) with
realistic payloads, so pages can be exercised end to end without an account. `run.mjs`
drives Daily Sharpen in headless Chromium at 360, 390 and 1280 px and checks:

- no horizontal overflow after every step (plan, lessons, mastery lesson, grading, system
  design, syllabus editor, map, all seven brain games, paper summaries)
- the Java/Python toggle switches lesson templates and reference solutions, including
  converting older single-language sessions
- grading, the score cap after viewing the solution, spaced-repetition updates
- syllabus add/remove, persistence to the db, and no JS errors

```bash
node claude-apps/tests/run.mjs "$PWD/claude-apps/dailysharpen.html" /tmp
```
