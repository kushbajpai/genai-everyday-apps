"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    RRF(d) = sum_{r in R} w_r / (k + rank_r(d))          rank is 1-based

Documents missing from a ranking contribute nothing for that ranking. Only
ranks are used -- never raw scores -- which is exactly why RRF can merge a
BM25 score (unbounded, corpus dependent) with a cosine similarity ([-1, 1])
without any calibration.

The constant ``k`` flattens the curve: with k = 0 rank 1 is worth 2x rank 2;
with k = 60 (the paper's default) rank 1 is worth only ~1.6% more than rank 2,
so agreement across retrievers dominates any single retriever's top pick.
"""

from __future__ import annotations

import logging
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_RRF_K: float = 60.0


@dataclass(frozen=True, slots=True)
class FusedHit:
    """One fused result: id, RRF score and the 1-based rank in each source list."""

    doc_id: Hashable
    score: float
    ranks: Mapping[str, int] = field(default_factory=dict)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Hashable]],
    *,
    k: float = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
    top_n: int | None = None,
) -> list[FusedHit]:
    """Fuse several best-first rankings of document ids into one.

    Args:
        rankings: retriever name -> ids ordered best-first.
        k: rank constant, must be >= 0.
        weights: optional retriever name -> non-negative weight (default 1.0).
        top_n: truncate the fused list (None = return all).

    Tie-breaking (deterministic): higher score, then present in more lists,
    then better (smaller) best rank, then first-seen order across rankings in
    the mapping's iteration order.

    Duplicate ids inside one ranking keep their first (best) position; later
    occurrences are ignored and logged.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be >= 0, got {k}")
    weights = weights or {}
    unknown = set(weights) - set(rankings)
    if unknown:
        raise ValueError(f"weights given for unknown rankings: {sorted(map(str, unknown))}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")

    scores: dict[Hashable, float] = {}
    ranks: dict[Hashable, dict[str, int]] = {}
    first_seen: dict[Hashable, int] = {}

    for name, ranking in rankings.items():
        w = float(weights.get(name, 1.0))
        seen: set[Hashable] = set()
        for position, doc_id in enumerate(ranking, start=1):
            if doc_id in seen:
                logger.warning("duplicate id %r in ranking %r ignored", doc_id, name)
                continue
            seen.add(doc_id)
            if doc_id not in first_seen:
                first_seen[doc_id] = len(first_seen)
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + position)
            ranks.setdefault(doc_id, {})[name] = position

    ordered = sorted(
        scores,
        key=lambda d: (-scores[d], -len(ranks[d]), min(ranks[d].values()), first_seen[d]),
    )
    if top_n is not None:
        ordered = ordered[: max(0, top_n)]
    return [FusedHit(doc_id=d, score=scores[d], ranks=dict(ranks[d])) for d in ordered]
