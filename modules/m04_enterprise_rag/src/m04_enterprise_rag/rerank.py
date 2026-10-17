"""Second-stage re-rankers behind one Protocol.

A bi-encoder embeds query and passage *independently* and compares vectors; a
cross-encoder reads the *pair* jointly and outputs a relevance score. Re-rankers
here all return scores in [0, 1] so a single relevance threshold works across
backends (after calibration - see the theory lesson).

* :class:`LexicalCrossScorer` - deterministic pairwise scorer used in tests.
* :class:`CrossEncoderReranker` - ``BAAI/bge-reranker-base`` via
  sentence-transformers (lazy import, optional).
* :class:`CohereReranker` - Cohere's hosted rerank endpoint via ``httpx``.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

from .errors import OptionalDependencyError, RerankError
from .models import RetrievedChunk
from .text_utils import bigrams, content_terms, is_number

logger = logging.getLogger(__name__)


@runtime_checkable
class Reranker(Protocol):
    """Scores (query, passage) pairs; higher is more relevant, range [0, 1]."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def rerank(
    reranker: Reranker, query: str, candidates: Sequence[RetrievedChunk], top_n: int | None = None
) -> list[RetrievedChunk]:
    """Apply ``reranker`` to first-stage candidates and return them re-ordered.

    Ties are broken by the original vector rank so the output is deterministic.
    """
    if not candidates:
        return []
    scores = reranker.score(query, [c.chunk.text for c in candidates])
    if len(scores) != len(candidates):
        raise RerankError(f"reranker returned {len(scores)} scores for {len(candidates)} candidates")
    for s in scores:
        if not math.isfinite(s):
            raise RerankError("reranker returned a non-finite score")
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].vector_rank))
    if top_n is not None:
        order = order[:top_n]
    return [
        candidates[i].model_copy(update={"rerank_score": float(scores[i]), "rank": new_rank})
        for new_rank, i in enumerate(order, start=1)
    ]


class LexicalCrossScorer:
    """Deterministic pairwise relevance scorer (a stand-in for a cross-encoder).

    Unlike cosine over independent embeddings, it inspects the pair jointly:

    * **coverage** - weighted fraction of the query's content terms present in
      the passage (numbers weigh ``number_weight`` because "$5,000" or "Tier 1"
      are what make policy questions specific);
    * **phrase** - fraction of the query's consecutive term pairs that also
      appear consecutively in the passage (word order matters).

    ``score = coverage_weight * coverage + (1 - coverage_weight) * phrase``.
    """

    def __init__(self, coverage_weight: float = 0.75, number_weight: float = 1.5) -> None:
        if not 0.0 <= coverage_weight <= 1.0:
            raise ValueError("coverage_weight must be in [0, 1]")
        self.coverage_weight = coverage_weight
        self.number_weight = number_weight

    def pair_score(self, query: str, passage: str) -> float:
        q_terms = list(dict.fromkeys(content_terms(query)))
        if not q_terms:
            return 0.0
        p_terms_list = content_terms(passage)
        p_terms = set(p_terms_list)
        weights = {t: self.number_weight if is_number(t) else 1.0 for t in q_terms}
        coverage = sum(w for t, w in weights.items() if t in p_terms) / sum(weights.values())
        q_bigrams = set(bigrams(q_terms))
        phrase = len(q_bigrams & set(bigrams(p_terms_list))) / len(q_bigrams) if q_bigrams else coverage
        return round(self.coverage_weight * coverage + (1.0 - self.coverage_weight) * phrase, 6)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [self.pair_score(query, p) for p in passages]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CrossEncoderReranker:
    """A real cross-encoder (default ``BAAI/bge-reranker-base``), lazily imported.

    BGE rerankers emit one logit per pair; we map it through a sigmoid so the
    output is in [0, 1] and comparable to a fixed refusal threshold.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        batch_size: int = 16,
        max_length: int = 512,
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise OptionalDependencyError("sentence-transformers", "CrossEncoderReranker") from exc
        try:
            self._model = CrossEncoder(model_name, max_length=max_length, device=device)
        except Exception as exc:  # pragma: no cover - network/model errors
            raise RerankError(f"could not load cross-encoder {model_name!r}: {exc}") from exc
        self._batch_size = batch_size
        logger.info("loaded cross-encoder %s", model_name)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:  # pragma: no cover - needs model
        if not passages:
            return []
        raw = self._model.predict([(query, p) for p in passages], batch_size=self._batch_size)
        values = [float(v) for v in raw]
        # Some sentence-transformers versions already apply a sigmoid for 1-label models.
        if any(v < 0.0 or v > 1.0 for v in values):
            values = [_sigmoid(v) for v in values]
        return values


class CohereReranker:
    """Cohere hosted re-ranking (``POST /v2/rerank``) over ``httpx``.

    The client is injectable so tests can use ``httpx.MockTransport``.
    """

    ENDPOINT = "https://api.cohere.com/v2/rerank"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "rerank-v3.5",
        client: httpx.Client | None = None,
        timeout_s: float = 20.0,
    ) -> None:
        key = api_key or os.environ.get("COHERE_API_KEY")
        if not key:
            raise RerankError("CohereReranker needs an api_key or the COHERE_API_KEY environment variable")
        self._model = model
        self._client = client or httpx.Client(timeout=timeout_s)
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        payload: dict[str, Any] = {
            "model": self._model,
            "query": query,
            "documents": list(passages),
            "top_n": len(passages),
        }
        try:
            response = self._client.post(self.ENDPOINT, json=payload, headers=self._headers)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            raise RerankError(f"cohere rerank HTTP {exc.response.status_code}: {exc.response.text[:200]}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RerankError(f"cohere rerank request failed: {exc}") from exc
        scores = [0.0] * len(passages)
        seen: set[int] = set()
        for item in body.get("results", []):
            index = item.get("index")
            value = item.get("relevance_score")
            if not isinstance(index, int) or not 0 <= index < len(passages) or not isinstance(value, int | float):
                raise RerankError(f"malformed cohere rerank result: {item!r}")
            scores[index] = float(value)
            seen.add(index)
        if len(seen) != len(passages):
            raise RerankError(f"cohere returned {len(seen)} scores for {len(passages)} documents")
        return scores
