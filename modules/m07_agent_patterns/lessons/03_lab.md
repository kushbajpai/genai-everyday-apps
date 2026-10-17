# Lab: Watching an Agent Debug Its Own IndexError

In this lab you run the Planner -> Coder -> Critic loop on an algorithm problem and watch it work through an `IndexError`, then a subtle logic bug, and finally to a passing solution. You will read the critic's evidence the way the coder model does, push the loop into its failure exits, and then run it live against Claude.

## Lab Setup and Goals

All commands run from the module directory:

```bash
cd modules/m07_agent_patterns
python -m pip install -r requirements.txt     # anthropic, pydantic, pytest; ruff is optional
python -m pytest tests -q                       # should be all green, offline, ~30 s
```

**Two modes:**

| Mode | Planner/Coder | Critic | Needs |
|---|---|---|---|
| `--mode offline` (default) | Scripted answers (`codegen/offline.py`) that reproduce a realistic trajectory | **Real**: AST checks, ruff if installed, pytest in the sandbox | Nothing |
| `--mode live` | `claude-opus-5-5` via `AnthropicStructuredLLM` | Real; add `--critic-llm` to have Claude write the diagnosis | `ANTHROPIC_API_KEY` |

In offline mode only the *model's words* are scripted. Every test result, traceback, line number and diagnosis you see is computed by actually running the drafts. Change a draft in `offline.py` and the output changes.

**Goals:**

1. See the evaluator's quantifiable signal (tests passed/total, failure kinds) turn into verbal feedback.
2. See verbal memory build up across iterations.
3. Trigger the `max_iterations` and `stagnated` exits on purpose.
4. Run the same loop live and compare its trajectory with the scripted one.

**Input sample:** the problem the agent is given (`codegen/problems.py`):

```text
Implement `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum of
every contiguous window of size k, left to right. Raise ValueError if k < 1. Return [] when nums
is empty or k > len(nums). Target O(n) time using a monotonic deque of indices.
```

It comes with nine trusted acceptance tests the coder never sees, for example:

```python
def test_window_of_one_is_identity() -> None:
    assert sliding_window_max([4, 2, 12, 3], 1) == [4, 2, 12, 3]


def test_stale_maximum_is_evicted() -> None:
    assert sliding_window_max([5, 1, 1, 1, 1], 2) == [5, 1, 1, 1]
```

## Step 1: Run the Offline Trajectory

```bash
python labs/run_reflection.py
```

**Expected output** (exactly what the script prints; exit code 0):

```text
=== Self-Reflecting Code Generator | problem=sliding_window_max | mode=offline ===
[planner] def sliding_window_max(nums: list[int], k: int) -> list[int]  (3 example(s), 4 requirement(s))
[planner] approach: Monotonic decreasing deque of indices; evict front when it leaves the window. O(n) time, O(k) space.
--- iteration 1 ---
coder   : Brute force: scan each window and keep the max.
critic  : FAIL  tests 2/12 passed | static: 0 blocking, 0 warning(s)
          IndexError x10: test_basic_example, test_window_of_one_is_identity, test_window_equals_length (+7 more)
          root cause: IndexError in 10 test(s) at solution.py:10: best = max(best, nums[start + offset]): IndexError: list index out of range
          reflection: A previous attempt failed with IndexError; audit every index expression against its loop bounds; the last valid index is len(seq) - 1.
--- iteration 2 ---
coder   : Rewrote with a monotonic deque; inner loop no longer indexes past the window; validate k.
critic  : FAIL  tests 8/12 passed | static: 0 blocking, 0 warning(s)
          AssertionError x4: test_window_of_one_is_identity, test_strictly_decreasing, test_stale_maximum_is_evicted (+1 more)
          root cause: AssertionError in 4 test(s): assert [4, 4, 12, 12] == [4, 2, 12, 3] | At index 1 diff: 4 != 2
          reflection: A previous attempt failed with AssertionError; trace the algorithm by hand on the failing input and find where actual diverges from expected.
--- iteration 3 ---
coder   : Eviction must fire when the front index equals i - k (it has left the window): use <=.
critic  : PASS  tests 12/12 passed | static: 0 blocking, 0 warning(s)
=== stop_reason=passed after 3 iteration(s); best iteration=3 ===
verbal memory carried between iterations:
  - Iteration 1: A previous attempt failed with IndexError; audit every index expression against its loop bounds; the last valid index is len(seq) - 1.
  - Iteration 2: A previous attempt failed with AssertionError; trace the algorithm by hand on the failing input and find where actual diverges from expected.
```

How to read it:

- The `[planner]` lines show the validated `CodePlan`: one function, its signature, 3 I/O examples that become extra tests, 4 requirements, and an O(n) approach. 12 tests = 9 acceptance + 3 plan examples.
- Each iteration prints the coder's stated rationale, the critic's **quantified** verdict, failures grouped by exception kind, the root cause, and the one-sentence reflection that goes into memory.
- The final block lists the verbal memory carried between iterations, which is exactly the "Lessons from earlier attempts" section the coder received.

`static: 0 blocking, 0 warning(s)` reflects these drafts: they are typed, documented and import only `collections`. If ruff is not installed, the critic silently uses AST-only checks and the output is the same.

## Step 2: Read Iteration 1 - The IndexError

The first draft (`DRAFT_1_INDEX_ERROR` in `codegen/offline.py`) is the brute-force solution a model often writes first:

```python
DRAFT_1_INDEX_ERROR = '''\
"""Sliding window maximum."""


def sliding_window_max(nums: list[int], k: int) -> list[int]:
    """Return the maximum of each window of size k."""
    result: list[int] = []
    for start in range(len(nums) - k + 1):
        best = nums[start]
        for offset in range(1, k + 1):
            best = max(best, nums[start + offset])
        result.append(best)
    return result
'''
```

The inner loop runs `offset` from 1 to `k` *inclusive*, so each window reads one element too many. At the last window, `start + k == len(nums)` and the read goes out of range. The critic gets this from pytest's JUnit XML:

```text
solution.py:10: in sliding_window_max
    best = max(best, nums[start + offset])
                     ^^^^^^^^^^^^^^^^^^^^
E   IndexError: list index out of range
```

and `locate_in_solution()` reduces it to `solution.py:10: best = max(best, nums[start + offset])`. That location is what makes the feedback actionable: the coder is told *which expression* is wrong, not just that "something" failed.

Two tests *passed* in iteration 1: `test_k_larger_than_input_returns_empty` and `test_empty_input_returns_empty`. For those inputs `range(len(nums) - k + 1)` is empty, so the buggy loop never runs. A partial pass ratio (2/12) like this is the progress signal `CheckReport.score` records.

**Exercise 2.1.** Run the critic on draft 1 directly and look at the full structured report:

```bash
python - <<'EOF'
import sys; sys.path.insert(0, "src")
from m07_agent_patterns.codegen.critic import CodeCritic
from m07_agent_patterns.codegen.offline import DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN
from m07_agent_patterns.codegen.problems import SLIDING_WINDOW_MAX
critique = CodeCritic(SLIDING_WINDOW_MAX).evaluate(DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN)
print(critique.report.tests.passed, critique.report.tests.failed, critique.report.score)
print(critique.report.tests.failures[0].traceback_tail)
EOF
```

Expected: `2 10 0.1667`, followed by the traceback tail shown above (headed by the `test_acceptance.py:7: in test_basic_example` frame).

## Step 3: Read Iteration 2 - The Logic Bug

The second draft switches to the intended monotonic deque. The IndexError is gone, and so is the missing `ValueError`, but there is a subtle off-by-one in eviction:

```python
DRAFT_2_STALE_INDEX = '''\
"""Sliding window maximum using a monotonic deque."""

from collections import deque


def sliding_window_max(nums: list[int], k: int) -> list[int]:
    """Return the maximum of each window of size k in O(n)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not nums or k > len(nums):
        return []
    window: deque[int] = deque()  # indices, values decreasing
    result: list[int] = []
    for i, value in enumerate(nums):
        if window and window[0] < i - k:
            window.popleft()
        while window and nums[window[-1]] <= value:
            window.pop()
        window.append(i)
        if i >= k - 1:
            result.append(nums[window[0]])
    return result
'''
```

The window ending at index `i` covers `[i - k + 1, i]`, so index `i - k` has *just* left it. The test `window[0] < i - k` keeps that stale index for one extra step. This bug never crashes. It only produces wrong answers, so the critic's signal changes from an exception to an assertion diff:

```text
AssertionError in 4 test(s): assert [4, 4, 12, 12] == [4, 2, 12, 3] | At index 1 diff: 4 != 2
Failing check: `assert sliding_window_max([4, 2, 12, 3], 1) == [4, 2, 12, 3]`
```

The `Failing check` line (taken from the test frame by `failing_check()`) gives the coder the **concrete input**. With `k = 1`, the stale `4` at index 0 survives into the window at index 1. Hand-tracing that one input is enough to find the bug, which is exactly what the reflection tells the coder to do.

Notice that `test_basic_example` *passes* with this bug. In that example a larger value always arrives before the stale maximum would matter. That is why acceptance suites need adversarial cases such as `test_stale_maximum_is_evicted`: happy-path examples hide eviction bugs.

The third draft changes `<` to `<=`, and all 12 tests pass.

## Step 4: Exhaust the Budget

Cap the loop at two iterations:

```bash
python labs/run_reflection.py --max-iterations 2
```

**Expected output** (exit code 1):

```text
=== Self-Reflecting Code Generator | problem=sliding_window_max | mode=offline ===
[planner] def sliding_window_max(nums: list[int], k: int) -> list[int]  (3 example(s), 4 requirement(s))
[planner] approach: Monotonic decreasing deque of indices; evict front when it leaves the window. O(n) time, O(k) space.
--- iteration 1 ---
coder   : Brute force: scan each window and keep the max.
critic  : FAIL  tests 2/12 passed | static: 0 blocking, 0 warning(s)
          IndexError x10: test_basic_example, test_window_of_one_is_identity, test_window_equals_length (+7 more)
          root cause: IndexError in 10 test(s) at solution.py:10: best = max(best, nums[start + offset]): IndexError: list index out of range
          reflection: A previous attempt failed with IndexError; audit every index expression against its loop bounds; the last valid index is len(seq) - 1.
--- iteration 2 ---
coder   : Rewrote with a monotonic deque; inner loop no longer indexes past the window; validate k.
critic  : FAIL  tests 8/12 passed | static: 0 blocking, 0 warning(s)
          AssertionError x4: test_window_of_one_is_identity, test_strictly_decreasing, test_stale_maximum_is_evicted (+1 more)
          root cause: AssertionError in 4 test(s): assert [4, 4, 12, 12] == [4, 2, 12, 3] | At index 1 diff: 4 != 2
          reflection: A previous attempt failed with AssertionError; trace the algorithm by hand on the failing input and find where actual diverges from expected.
=== stop_reason=max_iterations after 2 iteration(s); best iteration=2 ===
verbal memory carried between iterations:
  - Iteration 1: A previous attempt failed with IndexError; audit every index expression against its loop bounds; the last valid index is len(seq) - 1.
  - Iteration 2: A previous attempt failed with AssertionError; trace the algorithm by hand on the failing input and find where actual diverges from expected.
```

The loop stops with `max_iterations`, and `best iteration=2` is chosen because 8/12 beats 2/12. A caller gets the *best partial solution* plus the complete evidence trail, not an exception.

**Exercise 4.1 - stagnation.** In a Python shell, script the coder to return the same draft four times:

```bash
python - <<'EOF'
import sys; sys.path.insert(0, "src")
from m07_agent_patterns.codegen import build_loop, get_problem
from m07_agent_patterns.codegen.models import CodeDraft
from m07_agent_patterns.codegen.offline import DRAFT_1_INDEX_ERROR, SLIDING_WINDOW_PLAN
from m07_agent_patterns.llm import ScriptedLLM
same = CodeDraft(module_code=DRAFT_1_INDEX_ERROR, rationale="unchanged")
llm = ScriptedLLM({"planner": [SLIDING_WINDOW_PLAN], "coder": [same] * 4})
problem = get_problem("sliding_window_max")
result = build_loop(problem, planner_llm=llm, coder_llm=llm, max_iterations=6).run(problem)
print(result.stop_reason.value, len(result.iterations))
EOF
```

Expected on stdout: `stagnated 3`. Python's last-resort logging handler also writes two warnings to stderr: `iteration 2 resubmitted identical code (1/2)` and `iteration 3 resubmitted identical code (2/2)`. The first submission is evaluated. The second and third are recognised by their SHA-256, are **not** run again in the sandbox, and push the stagnation counter to the limit of 2.

**Exercise 4.2 - see the full fix.** `python labs/run_reflection.py --show-code` additionally prints the final `solution.py` (draft 3).

## Step 5: Go Live with Claude

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python labs/run_reflection.py --mode live --verbose
python labs/run_reflection.py --mode live --problem merge_intervals --critic-llm --show-code
```

What changes in live mode:

- `AnthropicStructuredLLM(effort_by_role={"coder": "high"})` serves all roles with `claude-opus-5-5`, using structured outputs through `messages.parse(output_format=...)`. No `temperature` is sent; the model rejects it.
- The trajectory is **not deterministic**. A strong model often solves `sliding_window_max` on the first try. In that case you see a single `PASS` iteration, which is the expected good outcome rather than a broken lab. To watch reflection at work, make the task harder: tighten the acceptance tests in `problems.py`, or add an `AlgorithmProblem` of your own.
- With `--critic-llm`, the diagnosis and reflection are written by Claude from the same evidence. Compare them with the deterministic ones: they are usually more specific ("the eviction condition should be `<=`"). Pass/fail is still decided by pytest.
- The final line prints call counts per role and the estimated cost at $4 / $20 per million input/output tokens.

If the key is missing, the script exits with code 2 and prints:

```text
cannot start live mode: ANTHROPIC_API_KEY is not set; use --mode offline or export a key.
```

## Debugging Notes and Common Failures

| Symptom | Likely cause | Fix |
|---|---|---|
| Every iteration shows `HarnessError: pytest exited 4 without a report` | pytest not importable by the sandbox's interpreter | The sandbox uses `sys.executable`; install pytest into *that* environment |
| Tests time out at 30 s even for correct code | Very slow machine or a heavy pytest plugin autoloading | Raise `SandboxLimits(timeout_s=...)`; set `PYTEST_DISABLE_PLUGIN_AUTOLOAD` in `_environment` |
| `MemoryError` during pytest start-up | `RLIMIT_AS` too low for your Python build plus plugins | Raise `SandboxLimits(memory_bytes=...)` (default 1.5 GiB) |
| `SandboxUnavailableError` | `NetworkIsolation.NAMESPACE` requested but user namespaces are disabled (common in Docker) | Use `AUTO` (socket guard) in dev; enable user namespaces or use a VM sandbox in prod |
| Live mode loops with identical code until `stagnated` | Feedback is not actionable, or the coder ignores memory | Run with `--critic-llm`; check the coder prompt contains the "Raw evidence" section |
| `LLMOutputError ... validation` in live mode | The model emitted an example where both `expected_json` and `raises` are set | The planner retry absorbs one failure; lower ambiguity in the problem statement |
| Plan examples fail but acceptance tests pass | The planner wrote a wrong example (`origin="plan_example"`) | Planner examples are model output too; the critic reports the origin of each failure so you can tell them apart |
| Tuple vs list mismatches in plan-example tests | JSON has no tuples; `json.loads` returns lists | Have functions return lists, or compare with normalisation |

To inspect a sandbox run by hand, copy what `_run_tests` writes (`solution.py`, `test_acceptance.py`, `test_plan_examples.py`, `pytest.ini`) into a scratch directory and run `python -m pytest -q --tb=short` there.

## Lab Extensions

1. **Held-out gate.** Split `acceptance_tests` into a visible set used in the loop and a hidden set run only on the final best attempt. Report both pass ratios. This is how you detect an agent that overfits to the evaluator.
2. **Property-based critic.** Add a Hypothesis test that compares `sliding_window_max` against a brute-force oracle on random inputs, and see how much sooner it exposes the eviction bug than the example tests do.
3. **Cost-aware loop.** Use `AnthropicStructuredLLM.usage` to stop the loop when estimated spend goes over a budget. Add a `StopReason.BUDGET` and a test for it.
4. **Reflection ablation.** Run live mode on a harder problem with `memory_window=0` and then with `memory_window=3`, ten runs each. Compare the iterations needed to pass; this is the Reflexion paper's experiment in miniature.
