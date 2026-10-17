# Autonomous Agent Design Patterns: Planning, Reflection & Sub-Tasks

Module 6 gave your agents memory: they can now remember what happened across turns and sessions. Memory alone does not make an agent good at hard tasks, though. A model that answers in one shot, with nothing checking its work and no plan, keeps making the same mistakes, however much context it has. This module covers the *control structures* that turn one LLM call into a system that breaks problems down, checks its own output against objective criteria, and improves across attempts.

By the end of this lesson you should be able to:

- name the four core agentic patterns and say which failure mode each one addresses;
- choose between plan-and-solve decomposition and reactive step-by-step execution for a given workload;
- design a Reflexion-style evaluator that grades worker output against *quantifiable* criteria and writes verbal feedback;
- draw, and then implement, a Planner-Worker-Evaluator loop that is guaranteed to terminate;
- explain why generated code must never run inside the agent's own interpreter.

## Why "Agentic" Is a Property of the Workflow, Not the Model

Senior engineers coming to AI usually treat the model as the whole product: pick the best model, write a good prompt, ship. For simple tasks that works. For tasks with many steps, or tasks whose output can be checked (code that has to pass tests, a report that has to cite real sources, a SQL query that has to return the right rows), most of the quality gain comes from the *workflow around* the model.

Look at how you write a non-trivial function yourself. You do not type 80 lines top to bottom and ship them. You sketch the approach, write a first draft, run the tests, read the traceback, form a hypothesis, fix it and run the tests again. A single LLM call is the first draft with no test run and no second look. An *agentic workflow* gives the model the rest of the loop.

Two consequences follow, and they shape everything else in this module:

1. **Model calls become components with contracts.** Once the output of one call feeds another (a plan feeds a coder; a critique feeds a revision), free-form text is a liability. Every role in this module emits a *Pydantic-validated structured output* through a `StructuredLLM` protocol. A malformed response is then an exception you can handle, not a silent corruption three steps later.
2. **Deterministic code owns control flow.** The model decides *content*: what the plan says, what the code does, what the critique recommends. Your Python decides *control*: how many iterations, when to stop, what counts as passing, which tools run, which actions are allowed. Production agent bugs mostly come from blurring that line, for example by letting the model decide when it is "done" or letting it pick its own budget.

The rest of this lesson builds on that split: language-model judgment inside a deterministic, bounded and observable harness.

## Andrew Ng's Four Core Agentic Patterns

In 2024 Andrew Ng grouped most of the agent work that holds up in practice into four design patterns. They are not frameworks. They are reusable shapes, comparable to "retry with backoff" or "circuit breaker" in distributed systems, and real systems combine them.

| Pattern | Core idea | Failure mode it addresses | Example in this module |
|---|---|---|---|
| **Reflection** | The model (or a second model) critiques an output, and the critique drives a revision | First-draft errors the model could fix if it looked again | Critic -> Coder revision loop |
| **Tool Use** | The model calls functions such as search, code execution or databases | Hallucinated facts and math; no access to the live world | Sandbox pytest run; mock `search`/`fetch` |
| **Planning** | The model decomposes a goal into ordered sub-tasks before acting | Losing the thread on long tasks; skipped requirements | Planner -> `CodePlan`; `ResearchPlan` with 4-6 steps |
| **Multi-Agent Collaboration** | Specialised roles with separate prompts and contexts work together | One prompt trying to be planner, coder and reviewer at once | Planner / Coder / Critic; Planner / Analyst / Evaluator / Synthesizer |

A few things about this table are easy to miss:

- **Reflection is only as good as its signal.** A model asked "is this code correct?" about its own code often says yes. Reflection pays off when the critique is *grounded*: test results, linter output, AST facts, retrieved evidence. In this module the Critic runs pytest first and only then asks a model to *interpret* the failures. The model never decides whether the tests passed.
- **Tool use is what makes reflection grounded.** Running the code is a tool call. That is why the patterns compose: Reflection plus Tool Use is the Reflexion architecture covered below.
- **"Multi-agent" usually means multiple *roles*, not multiple processes.** The Planner, Coder and Critic in our code generator can share one `AnthropicStructuredLLM` instance. What makes them separate agents is that each has its own system prompt, input contract and output schema, and so its own narrow job. Module 8 turns this into explicit graph orchestration. Here you will see that most of the value comes from role separation alone.
- **Planning is a bet.** Writing the plan up front costs tokens and latency, and it pays off only if the task has enough structure to plan. The next section covers when that bet is worth making.

## Plan-and-Solve vs Reactive Step-by-Step Execution

There are two basic ways to structure a multi-step agent.

**Reactive (ReAct-style) execution** interleaves thinking and acting: *Thought -> Action -> Observation -> Thought -> ...*. At every step the model sees everything so far and picks the next action. It adapts to surprises immediately, because the next step is always chosen in light of the latest observation.

**Plan-and-Solve (task decomposition)** separates the two. A planner first produces an explicit, structured list of sub-tasks. An executor then works through them, often with a cheaper model or none at all. The plan is a reviewable artifact, and you can validate it before spending money on execution.

```text
REACTIVE (one step at a time)              PLAN-AND-SOLVE (decompose first)

  goal                                       goal
   |                                          |
   v                                          v
 [LLM: think + pick action] <---+         [Planner LLM] --> plan: T1..Tn (validated schema)
   |                            |             |
   v                            |             v
 [tool]                         |         for each Ti:  [Worker: tool + LLM] --> result_i
   |                            |             |                 |
   v                            |             |   empty/failed? +--> [Re-planner] --> plan v2
 observation -------------------+             v
   (until model says "done")              [Evaluator] --> [Synthesizer] --> report
```

How they compare in production:

| Concern | Reactive | Plan-and-Solve |
|---|---|---|
| Adaptivity to surprises | Excellent: every step re-decides | Needs an explicit **re-planning** path |
| Cost | Large context re-sent every step; grows roughly with steps squared | Planning is paid once; workers get small, focused prompts |
| Auditability | The trajectory is only known afterwards | The plan is an artifact you can log, diff, approve and test |
| Guardrails | Hard: any tool can be chosen at any time | Easy: validate the plan (count, dependencies, allowed tools) before running |
| Failure mode | Loops, wandering, forgetting the original goal | A stale plan when reality diverges from the assumptions |
| Best for | Exploratory tasks with unknown structure (debugging a live system) | Tasks with recognisable structure (research reports, code with a spec, ETL) |

The pragmatic answer is **plan-and-solve with dynamic re-planning**. You get the auditability and cost profile of an upfront plan, and you only pay for adaptivity when a step actually fails. The `AutonomousResearchAnalyst` you build in the assignment works this way:

- The plan is *validated as a domain object*: 4-6 sub-tasks, unique ids, dependencies only on earlier steps. If the planner returns 7 sub-tasks, the validation error is fed back as a correction and the planner tries again, up to a bounded number of attempts.
- When a sub-task returns nothing (no search hits, every fetch failed, or no verifiable findings), a **re-planner** rewrites *only the not-yet-executed suffix* of the plan. Completed steps are frozen. The revised plan has to satisfy the same invariants as the original, so the re-planner cannot quietly grow the plan to 12 steps.
- If the re-planner fails or proposes something illegal, a deterministic fallback (broaden the query) takes over. When budgets run out, the step is *abandoned and recorded as a known gap* rather than retried forever.

Plan-and-Solve also has a prompting ancestor: the Plan-and-Solve prompting paper (Wang et al., 2023) showed that asking a model to "devise a plan, then carry it out" improved multi-step reasoning over plain chain-of-thought. The agentic version moves the plan out of the prompt and into a data structure your code controls.

## The Reflexion Architecture: Evaluators, Quantifiable Criteria and Verbal Memory

Reflexion (Shinn et al., 2023) gave reflection a precise structure. It has three components:

1. **Actor (worker).** Produces an attempt: code, an answer or an action sequence.
2. **Evaluator.** Scores the attempt. The key word is *quantifiable*: unit tests passed/failed, exact-match against a reference, a heuristic score. A vague "looks good" is not an evaluation.
3. **Self-reflection model.** Turns the evaluator's sparse signal ("7 of 12 tests failed") into *verbal feedback*: a natural-language diagnosis and lesson such as "the loop bound overruns the list; the last valid index is `len(nums) - 1`". That text is stored in an episodic **verbal memory** and placed in the actor's prompt on the next attempt.

The idea behind it is that verbal memory works as a gradient you do not have to train. Reinforcement learning would need thousands of episodes to learn from a scalar reward. Reflexion gets a similar improvement inside a single task by turning the reward into language the model can act on immediately. On code benchmarks such as HumanEval, the original paper reported large pass@1 gains over the same model without reflection.

Designing a good evaluator is the main engineering work. Here are the criteria used in this module.

**For the code generator (the Critic):**

| Criterion | How it is measured | Blocking? |
|---|---|---|
| Parses | `ast.parse` succeeds | Yes |
| Policy | AST visitor: imports on the allowlist only; no `eval`/`exec`/`open`; no dunder introspection | Yes, and the code is **not executed** |
| Contract | Every required function exists; positional arity matches the planned signature | Yes |
| Lint | ruff `E9,F,B` (undefined names are errors; style is a warning) | Only `E9`/`F821`-class |
| Behaviour | Trusted acceptance tests plus tests generated from the planner's examples, run under pytest in a sandbox | Yes |
| Progress score | `passed / total` tests (0 if blocked) | Used to choose the best attempt |

**For the research analyst (the Evaluator):**

| Criterion | How it is measured | Owner |
|---|---|---|
| Evidence exists | Each finding's quote must appear verbatim in a fetched document | Code |
| Commercial bias | Share of findings from `vendor` + `blog` sources above 40% | Code (heuristic audit) |
| Source concentration | One source type supplies more than 60% of findings | Code |
| Staleness | Cited source older than N years relative to `as_of` | Code |
| Coverage gap | A planned sub-task was abandoned | Code |
| Missing counter-evidence, contradictions | Semantic judgment | LLM evaluator |

Note the split again. **Anything that can be computed is computed.** The LLM evaluator adds the semantic judgments code cannot make ("the timeline claims come only from vendor press releases"), and code keeps the final say. An open high-severity issue forces the verdict to `revise` even if the model said `accept`.

Verbal memory needs some engineering as well:

- **Bound it.** The loop keeps the last `memory_window` reflections (default 3). Unbounded memory bloats the prompt and lets early, since-corrected diagnoses mislead later attempts.
- **Keep it one sentence.** The `RevisionFeedback.reflection` field is defined as "a one-sentence lesson to remember across iterations". Separate *lessons* (persistent) from *instructions* (this revision only).
- **Pair it with raw evidence.** The coder prompt contains the critic's diagnosis *and* the raw failing test names, messages and traceback tails. When the diagnosis is wrong, the raw evidence lets the coder recover. When the evidence is noisy, the diagnosis focuses the coder.

## The Planner-Worker-Evaluator Control Loop

Combining the patterns gives the canonical control flow. Here is the version you will implement for code generation, with every arrow labelled with the typed contract it carries:

```text
                         AlgorithmProblem (statement + entrypoints + trusted tests)
                                         |
                                         v
                              +---------------------+
                              |      PLANNER        |  -> CodePlan (functions, signatures,
                              |  (LLM, structured)  |     requirements, I/O examples)
                              +---------------------+
                                         |  entrypoints missing? -> corrective retry (bounded)
                                         v
           +-------------------->+---------------------+
           |                     |    CODER (worker)   |  -> CodeDraft (module_code, rationale)
           |                     |  (LLM, structured)  |
           |                     +---------------------+
           |                                |
           |                                v   sha256(code) seen before? -> stagnation++
           |                     +---------------------+
           |                     |       CRITIC        |  1. ast.parse + policy AST checks
           |                     |  (evaluator)        |  2. ruff (if installed)
           |                     |                     |  3. pytest in subprocess sandbox
           |                     |                     |     (timeout, rlimits, no network)
           |                     |                     |  4. diagnosis: LLM or deterministic
           |                     +---------------------+
           |                                |
           |                   +------------+-------------+
           |                   |                          |
           |              passed?                    not passed
           |                   |                          |
           |                   v                          v
           |              STOP: PASSED      iteration == max?  -> STOP: MAX_ITERATIONS
           |                                stagnation >= limit? -> STOP: STAGNATED
           |                                          |
           |      reflections.append(feedback.reflection)   (verbal memory, last N kept)
           +------------------------------------------+
                 next prompt = plan + memory + previous code + diagnosis + raw evidence

   (any LLMError from planner/coder -> STOP: LLM_FAILURE, best attempt so far still returned)
```

Things to notice in the diagram:

- **The planner runs once.** Code-generation plans rarely need revising mid-loop; the plan is the spec. The research agent, by contrast, re-plans when a step comes back empty. Whether to re-plan depends on how often the environment surprises you.
- **The Critic is mostly not an LLM.** Steps 1-3 are deterministic. Step 4 *may* use an LLM to write better feedback, and it falls back to a rule-based diagnosis if that call fails. The loop works with no critic LLM at all, and the offline lab runs that way.
- **There are four exits and only one of them is success.** A loop with a single exit condition ("until it passes") is a production incident waiting to happen.
- **The loop returns the best attempt, not the last.** A later attempt can regress. `ReflectionResult.best_iteration` is the first passing iteration or, failing that, the one with the highest pass ratio.

The research analyst follows the same template with different roles: the Planner produces `ResearchPlan`, the Analyst (worker) runs search -> fetch -> extract per sub-task, the Evaluator audits the aggregate, and the Synthesizer writes the report. The evaluation loop is bounded by `max_eval_rounds`, and each round can launch at most `max_followups_per_round` follow-up sub-tasks.

## Termination, Budgets and Failure Modes

An autonomous loop has to be provably finite. Here are the budget dimensions every loop in this module enforces, with the failure each one prevents:

| Budget | Where | Prevents |
|---|---|---|
| `max_iterations` | Reflection loop | Endless revise cycles on an unsolvable problem |
| `stagnation_limit` | Reflection loop | Paying for identical resubmissions (the model is stuck) |
| `memory_window` | Reflection loop | Prompt bloat; stale lessons misleading later attempts |
| `max_attempts` / `max_plan_attempts` | Planners | Infinite schema-correction loops |
| `max_replans_per_subtask` | Research executor | One unsearchable topic consuming the whole budget |
| `max_total_replans` | Research executor | Many partly failing steps compounding |
| `max_eval_rounds`, `max_followups_per_round` | Research evaluation | An evaluator that is never satisfied |
| Sandbox `timeout_s`, CPU and memory rlimits | Critic | Infinite loops and memory bombs in generated code |

Common failure modes, with the countermeasure built into the code:

1. **The self-congratulating critic.** An LLM asked to review its own output approves it. *Countermeasure:* pass/fail comes from tests and computed checks only. The LLM only explains failures.
2. **Feedback that oscillates.** Iteration 3 re-introduces the bug fixed in iteration 2. *Countermeasure:* verbal memory carries forward the *lessons*, not just the latest diagnosis, and the best-so-far tracker means a regression never becomes the final answer.
3. **Overfitting to the evaluator.** The coder special-cases test inputs (`if nums == [1, 3, -1]: return [...]`). *Countermeasure:* acceptance tests are not shown to the coder, only failing names, messages and traceback tails. In production, also keep a held-out test set the loop never sees.
4. **Plan drift.** The re-planner keeps adding steps until the plan no longer answers the question. *Countermeasure:* every revision is re-validated against the same invariants (4-6 steps) and completed steps are frozen.
5. **Hallucinated evidence.** The analyst invents a quote, or the synthesizer cites a URL that was never fetched. *Countermeasure:* findings must quote their source verbatim (normalised substring check), and the citation guard removes any URL the run did not fetch and verify.
6. **Silent degradation.** The evaluator LLM is down, so the run "succeeds" with no evaluation. *Countermeasure:* the fallback is explicit and recorded ("heuristic audit only"), lowers confidence and appears in the report.

## Safety: Executing Model-Generated Code

A Critic that runs tests is a remote code execution service whose client is a language model. The model is not malicious, but its output is *untrusted*: it can be wrong in dangerous ways (`shutil.rmtree` on the wrong path, an infinite loop, a 50 GB allocation), and a prompt injection upstream can make it actively hostile.

The rule is simple: **never `exec()` generated code in the agent's own interpreter.** The defence-in-depth stack this module implements, from outermost to innermost:

```text
 +---------------------------------------------------------------------+
 | 0. Static gate (in-process, never executes): ast.parse + allowlist  |
 |    -> any violation means the code is NOT run at all                |
 +---------------------------------------------------------------------+
 | 1. Separate process: subprocess.Popen(python -s -m pytest ...)      |
 | 2. Fresh temp dir as CWD and HOME, deleted afterwards                |
 | 3. Scrubbed env: no API keys, no proxy vars, PYTHONHASHSEED=0        |
 | 4. Wall-clock timeout -> killpg(SIGKILL) on the whole process group  |
 | 5. setrlimit: CPU s, address space, file size, open files, no core   |
 | 6. Network: unshare -rn (private netns) when available               |
 |    + sitecustomize socket guard (connect/DNS raise) always           |
 +---------------------------------------------------------------------+
 | Production upgrade: same contract inside gVisor / Firecracker /     |
 | a locked-down container with seccomp and a read-only root fs        |
 +---------------------------------------------------------------------+
```

Why each layer is there:

- **The static gate first.** It is cheap, deterministic, and it means obviously dangerous code (`import os`, `subprocess`, `eval`) never reaches an interpreter. Its findings also become precise revision feedback ("AST010 line 1: import of 'os' is not on the allowlist").
- **Process boundary.** A crash, `sys.exit`, a monkey-patch or a segfault in generated code cannot corrupt the agent's state.
- **Process group kill.** `subprocess.run(timeout=...)` kills only the direct child. If generated code forks, the grandchildren survive. `start_new_session=True` plus `os.killpg` kills the whole tree.
- **rlimits.** A timeout does not stop a memory bomb that takes the host down in two seconds. `RLIMIT_AS` makes the allocation raise `MemoryError` inside the child.
- **Two network layers.** `unshare -rn` gives the child a network namespace with no interfaces, which is real isolation but not always available (some containers forbid user namespaces). The socket guard is weaker (C extensions can bypass it), but it always applies. Use `NetworkIsolation.NAMESPACE` to *fail closed* when real isolation is required.

This is a sandbox for *cooperative-but-buggy* code. If you accept code from untrusted users, or your agent processes untrusted documents that could inject instructions, run the same contract inside a VM-grade sandbox. The interface (`run_python(workdir, args) -> SandboxResult`) stays the same, which is why it is a class you can swap out.

## Naive vs Production Agent Loops

Here is the whole lesson in one contrast. A naive self-correcting code generator looks like this:

```python
code = llm("Write sliding_window_max")              # NAIVE - do not ship
for _ in range(10):
    review = llm(f"Is this code correct? {code}")      # model grades itself
    if "yes" in review.lower():                          # string-matching free text
        break
    code = llm(f"Fix it: {review}\n{code}")             # no evidence, no memory
exec(code)                                               # runs untrusted code in-process
```

What is wrong with it: the pass/fail signal is an opinion, not a test; free text is string-matched; nothing stops an endless loop except an arbitrary 10; there is no memory of earlier lessons; identical resubmissions are paid for again; the last attempt is returned even if it regressed; and the code runs with full access to the agent's secrets and filesystem.

The production version you will read in the next lesson differs on every one of those points:

| Concern | Naive | Production (this module) |
|---|---|---|
| Pass/fail signal | Model opinion | pytest exit status + JUnit XML parsed into `TestRunReport` |
| Output format | Free text | Pydantic models via structured outputs |
| Feedback | "Fix it" | Root cause + ordered instructions + raw failing evidence |
| Memory | None | Bounded verbal memory of one-sentence lessons |
| Termination | Magic number | Max iterations, stagnation detection, LLM-failure exit |
| Result | Last attempt | Best attempt (passing, or highest pass ratio) |
| Execution | `exec` in-process | Static gate + sandboxed subprocess |
| Testability | Needs a live model | `ScriptedLLM` fake; fully offline test suite |

**Key takeaways**

- The four patterns (Reflection, Tool Use, Planning, Multi-Agent) are composable shapes, and the strongest systems combine all four.
- Reflection works when the critique is grounded in tool output. Reflexion formalises this as actor, evaluator (quantifiable) and self-reflection (verbal memory).
- Prefer plan-and-solve with dynamic re-planning for structured tasks. Validate plans as domain objects and freeze completed steps.
- Code owns control flow, budgets and the final verdict; models own content.
- Generated code is untrusted input. Gate it statically, run it in a separate, limited, network-less process, and never `exec` it in your own interpreter.

Next, Module 8 (Graph Orchestration) takes these hand-written loops and expresses them as explicit state graphs with checkpoints, so the same patterns can be paused, resumed and inspected.
