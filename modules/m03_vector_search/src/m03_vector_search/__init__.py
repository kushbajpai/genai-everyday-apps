"""Module 3 - High-Dimensional Embeddings & Native Vector Search."""

from .bm25 import BM25Index, BM25Params
from .embedders import (
    Embedder,
    EmbeddingError,
    FittableEmbedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    VoyageEmbedder,
)
from .hybrid import (
    Document,
    EngineNotIndexedError,
    HybridSearchConfig,
    HybridSearchEngine,
    SearchHit,
)
from .rrf import DEFAULT_RRF_K, FusedHit, reciprocal_rank_fusion
from .text import tokenize
from .vector_index import InMemoryVectorIndex, Metric, VectorHit
from .vector_math import (
    VectorMathError,
    cosine_similarity,
    cosine_similarity_matrix,
    dot,
    euclidean_distance,
    l2_norm,
    matvec,
    normalize,
    py_cosine_similarity,
    py_dot,
    py_euclidean_distance,
    py_l2_norm,
    squared_euclidean_matrix,
    top_k_indices,
)

__all__ = [
    "DEFAULT_RRF_K",
    "BM25Index",
    "BM25Params",
    "Document",
    "Embedder",
    "EmbeddingError",
    "EngineNotIndexedError",
    "FittableEmbedder",
    "FusedHit",
    "HashingEmbedder",
    "HybridSearchConfig",
    "HybridSearchEngine",
    "InMemoryVectorIndex",
    "Metric",
    "SearchHit",
    "SentenceTransformerEmbedder",
    "VectorHit",
    "VectorMathError",
    "VoyageEmbedder",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "dot",
    "euclidean_distance",
    "l2_norm",
    "matvec",
    "normalize",
    "py_cosine_similarity",
    "py_dot",
    "py_euclidean_distance",
    "py_l2_norm",
    "reciprocal_rank_fusion",
    "squared_euclidean_matrix",
    "tokenize",
    "top_k_indices",
]
