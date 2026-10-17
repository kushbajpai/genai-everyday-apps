"""Algorithm problems with trusted acceptance tests (the Critic's ground truth)."""

from __future__ import annotations

from .models import AlgorithmProblem

SLIDING_WINDOW_MAX = AlgorithmProblem(
    name="sliding_window_max",
    statement=(
        "Implement `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum of "
        "every contiguous window of size k, left to right. Raise ValueError if k < 1. Return [] when nums "
        "is empty or k > len(nums). Target O(n) time using a monotonic deque of indices."
    ),
    entrypoints=["sliding_window_max"],
    acceptance_tests='''\
import pytest

from solution import sliding_window_max


def test_basic_example() -> None:
    assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]


def test_window_of_one_is_identity() -> None:
    assert sliding_window_max([4, 2, 12, 3], 1) == [4, 2, 12, 3]


def test_window_equals_length() -> None:
    assert sliding_window_max([2, 9, 4], 3) == [9]


def test_k_larger_than_input_returns_empty() -> None:
    assert sliding_window_max([1, 2], 5) == []


def test_empty_input_returns_empty() -> None:
    assert sliding_window_max([], 3) == []


def test_invalid_k_raises() -> None:
    with pytest.raises(ValueError):
        sliding_window_max([1, 2, 3], 0)


def test_strictly_decreasing() -> None:
    assert sliding_window_max([9, 8, 7, 6, 5], 2) == [9, 8, 7, 6]


def test_stale_maximum_is_evicted() -> None:
    assert sliding_window_max([5, 1, 1, 1, 1], 2) == [5, 1, 1, 1]


def test_long_ascending_input() -> None:
    result = sliding_window_max(list(range(10_000)), 100)
    assert len(result) == 9_901
    assert result[0] == 99 and result[-1] == 9_999
''',
)

MERGE_INTERVALS = AlgorithmProblem(
    name="merge_intervals",
    statement=(
        "Implement `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all "
        "overlapping or touching closed intervals [start, end] and returns them sorted by start. "
        "Raise ValueError if any interval has start > end or does not have exactly two elements. "
        "Do not mutate the input."
    ),
    entrypoints=["merge_intervals"],
    acceptance_tests='''\
import copy

import pytest

from solution import merge_intervals


def test_basic_merge() -> None:
    assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]


def test_touching_intervals_merge() -> None:
    assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]


def test_unsorted_input() -> None:
    assert merge_intervals([[8, 10], [1, 3], [2, 6]]) == [[1, 6], [8, 10]]


def test_contained_interval() -> None:
    assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]


def test_empty() -> None:
    assert merge_intervals([]) == []


def test_invalid_interval_raises() -> None:
    with pytest.raises(ValueError):
        merge_intervals([[5, 1]])


def test_input_not_mutated() -> None:
    data = [[1, 3], [2, 4]]
    snapshot = copy.deepcopy(data)
    merge_intervals(data)
    assert data == snapshot
''',
)

PROBLEMS: dict[str, AlgorithmProblem] = {p.name: p for p in (SLIDING_WINDOW_MAX, MERGE_INTERVALS)}


def get_problem(name: str) -> AlgorithmProblem:
    try:
        return PROBLEMS[name]
    except KeyError:
        raise KeyError(f"unknown problem {name!r}; choose from {sorted(PROBLEMS)}") from None
