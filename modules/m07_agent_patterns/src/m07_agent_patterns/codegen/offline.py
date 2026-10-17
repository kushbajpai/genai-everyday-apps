"""Scripted Planner/Coder responses that reproduce a realistic debugging trajectory.

The three drafts below are the kind of code a model really produces on this
problem: a brute-force loop with an off-by-one (IndexError), then a deque
rewrite with a stale-index eviction bug (wrong answers), then the fix. The
Critic is NOT scripted - it genuinely runs pytest on each draft.
"""

from __future__ import annotations

from ..llm import ScriptedLLM
from .models import CodeDraft, CodePlan, FunctionExample, FunctionSpec

SLIDING_WINDOW_PLAN = CodePlan(
    summary="Single public function computing per-window maxima with a monotonic deque.",
    functions=[
        FunctionSpec(
            name="sliding_window_max",
            signature="def sliding_window_max(nums: list[int], k: int) -> list[int]",
            purpose="Return the maximum of each contiguous window of size k.",
            requirements=[
                "Raise ValueError when k < 1.",
                "Return [] when nums is empty or k > len(nums).",
                "Output length is len(nums) - k + 1 for valid inputs.",
                "O(n) time: each index enters and leaves the deque at most once.",
            ],
            edge_cases=["k == 1", "k == len(nums)", "strictly decreasing input", "duplicates"],
            examples=[
                FunctionExample(args_json="[[1, 3, -1, -3, 5, 3, 6, 7], 3]", expected_json="[3, 3, 5, 5, 6, 7]"),
                FunctionExample(args_json="[[4, 2], 1]", expected_json="[4, 2]"),
                FunctionExample(args_json="[[1, 2, 3], 0]", raises="ValueError"),
            ],
        )
    ],
    algorithm_notes="Monotonic decreasing deque of indices; evict front when it leaves the window. O(n) time, O(k) space.",
)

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

DRAFT_3_CORRECT = '''\
"""Sliding window maximum using a monotonic deque."""

from collections import deque


def sliding_window_max(nums: list[int], k: int) -> list[int]:
    """Return the maximum of each window of size k in O(n) time, O(k) space."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not nums or k > len(nums):
        return []
    window: deque[int] = deque()  # indices whose values are strictly decreasing
    result: list[int] = []
    for i, value in enumerate(nums):
        # The window covering index i is [i - k + 1, i]; index i - k has just left it.
        if window and window[0] <= i - k:
            window.popleft()
        while window and nums[window[-1]] <= value:
            window.pop()
        window.append(i)
        if i >= k - 1:
            result.append(nums[window[0]])
    return result
'''

SCRIPTED_DRAFTS: list[CodeDraft] = [
    CodeDraft(module_code=DRAFT_1_INDEX_ERROR, rationale="Brute force: scan each window and keep the max."),
    CodeDraft(
        module_code=DRAFT_2_STALE_INDEX,
        rationale="Rewrote with a monotonic deque; inner loop no longer indexes past the window; validate k.",
        addressed_feedback=["IndexError from nums[start + offset]", "ValueError for k < 1"],
    ),
    CodeDraft(
        module_code=DRAFT_3_CORRECT,
        rationale="Eviction must fire when the front index equals i - k (it has left the window): use <=.",
        addressed_feedback=["stale maximum kept one step too long (off-by-one in eviction)"],
    ),
]


def sliding_window_script(drafts: list[CodeDraft] | None = None) -> ScriptedLLM:
    """A ScriptedLLM serving the planner and coder roles for the lab trajectory."""
    return ScriptedLLM({"planner": [SLIDING_WINDOW_PLAN], "coder": list(drafts or SCRIPTED_DRAFTS)})
