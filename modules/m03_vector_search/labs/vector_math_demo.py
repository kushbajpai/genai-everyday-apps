"""Cosine vs. dot product vs. Euclidean distance on hand-picked vectors.

Usage: python labs/vector_math_demo.py
"""

from __future__ import annotations

import numpy as np
from _bootstrap import SRC  # noqa: F401  (side effect: sys.path)

from m03_vector_search import (
    InMemoryVectorIndex,
    Metric,
    cosine_similarity,
    dot,
    euclidean_distance,
    normalize,
    py_cosine_similarity,
)


def main() -> None:
    query = np.array([1.0, 1.0, 0.0])
    docs = {
        "short_on_topic": np.array([1.0, 0.9, 0.0]),  # same direction, small magnitude
        "long_on_topic": np.array([10.0, 9.0, 0.0]),  # same direction, 10x magnitude
        "long_off_topic": np.array([6.0, 0.0, 6.0]),  # big magnitude, different direction
    }
    print(f"{'doc':<16}{'dot':>8}{'cosine':>9}{'L2':>8}{'L2(unit)':>10}")
    for name, v in docs.items():
        print(
            f"{name:<16}{dot(query, v):>8.3f}{cosine_similarity(query, v):>9.4f}"
            f"{euclidean_distance(query, v):>8.3f}{euclidean_distance(normalize(query), normalize(v)):>10.4f}"
        )

    # Identity for unit vectors: ||a-b||^2 = 2 - 2 cos(a, b)
    a, b = normalize(query), normalize(docs["long_off_topic"])
    lhs = euclidean_distance(a, b) ** 2
    rhs = 2 - 2 * cosine_similarity(a, b)
    print(f"\nunit vectors: ||a-b||^2 = {lhs:.4f}  2 - 2cos = {rhs:.4f}")
    print(f"pure-python cosine agrees: {py_cosine_similarity(list(query), list(docs['long_on_topic'])):.4f}")
    print(f"zero vector cosine (defined as 0.0): {cosine_similarity(query, np.zeros(3)):.1f}")

    for metric in (Metric.DOT, Metric.COSINE, Metric.L2):
        index = InMemoryVectorIndex(dim=3, metric=metric)
        index.add(list(docs), np.stack(list(docs.values())))
        ranking = [h.id for h in index.search(query, k=3)]
        print(f"{metric.value:>6} ranking: {ranking}")


if __name__ == "__main__":
    main()
