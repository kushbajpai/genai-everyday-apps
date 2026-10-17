"""Wire up offline or live component sets for the labs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

from .embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .heuristic_llm import HeuristicLLM
from .llm import AnthropicLLM, LLMClient
from .rerank import CohereReranker, CrossEncoderReranker, LexicalCrossScorer, Reranker
from .vectorstore import ChromaVectorStore, InMemoryVectorStore, VectorStore

logger = logging.getLogger(__name__)

StoreKind = Literal["chroma", "memory"]
RerankerKind = Literal["lexical", "bge", "cohere"]
EmbedderKind = Literal["hashing", "bge"]


@dataclass
class Components:
    embedder: Embedder
    store: VectorStore
    reranker: Reranker
    llm: LLMClient
    mode: str


def build_components(
    live: bool = False,
    store: StoreKind = "chroma",
    reranker: RerankerKind = "lexical",
    embedder: EmbedderKind = "hashing",
    persist_directory: str | None = None,
) -> Components:
    """Offline = HeuristicLLM; live = Claude. Embedder/reranker/store chosen independently."""
    emb: Embedder = SentenceTransformerEmbedder() if embedder == "bge" else HashingEmbedder()
    vs: VectorStore = (
        ChromaVectorStore(persist_directory=persist_directory) if store == "chroma" else InMemoryVectorStore(emb.dimension)
    )
    rr: Reranker
    if reranker == "bge":
        rr = CrossEncoderReranker()
    elif reranker == "cohere":
        rr = CohereReranker()
    else:
        rr = LexicalCrossScorer()
    llm: LLMClient = AnthropicLLM() if live else HeuristicLLM()
    mode = "live (claude-opus-5-5)" if live else "offline (HeuristicLLM)"
    logger.info("components: mode=%s store=%s reranker=%s embedder=%s", mode, store, reranker, embedder)
    return Components(embedder=emb, store=vs, reranker=rr, llm=llm, mode=mode)
