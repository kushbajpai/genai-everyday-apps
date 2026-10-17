"""Okapi BM25 over a precomputed sparse term-document matrix (no external deps).

For query q and document d::

    score(q, d) = sum_{t in q} IDF(t) * tf(t,d) * (k1 + 1)
                                 / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))      # Lucene variant, always > 0

Everything except the sum over query terms depends only on the corpus, so the
index precomputes the full per-(term, doc) weight at build time and stores it
in CSC (compressed sparse column) layout -- one contiguous slice per term::

    term_ptr  : int64[V + 1]   term t's postings live in [term_ptr[t], term_ptr[t+1])
    doc_idx   : int32[nnz]     row (document) indices
    weights   : float32[nnz]   precomputed BM25 contribution of (t, d)

Query time is then ``scores[doc_idx[slice]] += weights[slice]`` per query
term: a handful of vectorized scatter-adds, independent of vocabulary size.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from .text import tokenize
from .vector_math import top_k_indices

logger = logging.getLogger(__name__)


class BM25Params(BaseModel):
    """BM25 hyper-parameters. k1 controls TF saturation, b length normalization."""

    model_config = ConfigDict(frozen=True)

    k1: float = Field(default=1.2, ge=0.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)


class BM25Index:
    """Immutable BM25 index built once from a list of texts."""

    def __init__(
        self,
        texts: Sequence[str],
        params: BM25Params | None = None,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ) -> None:
        self.params = params or BM25Params()
        self._tokenizer = tokenizer
        self.n_docs = len(texts)

        doc_tfs: list[Counter[str]] = []
        doc_len = np.zeros(self.n_docs, dtype=np.float64)
        df: Counter[str] = Counter()
        for i, text in enumerate(texts):
            tf = Counter(tokenizer(text))
            doc_tfs.append(tf)
            doc_len[i] = sum(tf.values())
            df.update(tf.keys())

        self.vocab: dict[str, int] = {term: j for j, term in enumerate(sorted(df))}
        self.avgdl = float(doc_len.mean()) if self.n_docs and doc_len.sum() > 0 else 1.0
        n_terms = len(self.vocab)

        self.idf = np.zeros(n_terms, dtype=np.float64)
        for term, j in self.vocab.items():
            self.idf[j] = math.log(1.0 + (self.n_docs - df[term] + 0.5) / (df[term] + 0.5))

        # Build CSC arrays: bucket postings per term, in document order.
        counts = np.zeros(n_terms + 1, dtype=np.int64)
        for tf in doc_tfs:
            for term in tf:
                counts[self.vocab[term] + 1] += 1
        self.term_ptr = np.cumsum(counts)
        nnz = int(self.term_ptr[-1])
        self.doc_idx = np.empty(nnz, dtype=np.int32)
        raw_tf = np.empty(nnz, dtype=np.float64)
        cursor = self.term_ptr[:-1].copy()
        for i, tf in enumerate(doc_tfs):
            for term, c in tf.items():
                j = self.vocab[term]
                pos = cursor[j]
                self.doc_idx[pos] = i
                raw_tf[pos] = c
                cursor[j] += 1

        k1, b = self.params.k1, self.params.b
        term_of_posting = np.repeat(np.arange(n_terms), np.diff(self.term_ptr))
        norm = k1 * (1.0 - b + b * doc_len[self.doc_idx] / self.avgdl)
        self.weights = (self.idf[term_of_posting] * raw_tf * (k1 + 1.0) / (raw_tf + norm)).astype(np.float32)
        logger.info("BM25Index built: %d docs, %d terms, %d postings", self.n_docs, n_terms, nnz)

    def query_terms(self, query: str) -> Counter[int]:
        """Query term ids with multiplicity; out-of-vocabulary terms are dropped."""
        return Counter(self.vocab[t] for t in self._tokenizer(query) if t in self.vocab)

    def score(self, query: str) -> NDArray[np.float32]:
        """Dense ``(n_docs,)`` score vector for ``query`` (0.0 = no term matched)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for j, qtf in self.query_terms(query).items():
            lo, hi = self.term_ptr[j], self.term_ptr[j + 1]
            # doc_idx is unique within one term's slice, so fancy-index += is safe.
            scores[self.doc_idx[lo:hi]] += self.weights[lo:hi] * qtf
        return scores

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Top-k ``(doc_index, score)`` pairs; documents with score 0 are excluded."""
        scores = self.score(query)
        top = top_k_indices(scores, k)
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0.0]
