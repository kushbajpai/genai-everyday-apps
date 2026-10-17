"""Module 4 - Enterprise RAG & Ragas triangulation.

Public API re-exported for convenience; see the individual modules for details.
"""

from .chunking import (
    Chunker,
    FixedSizeChunker,
    MarkdownStructureChunker,
    RecursiveCharacterChunker,
    SemanticChunker,
)
from .embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from .enterprise import (
    EnterpriseRAGConfig,
    EnterpriseRAGPipeline,
    EnterpriseRAGResponse,
)
from .errors import LLMError, RAGError, RerankError, VectorStoreError
from .evaluation import (
    EvalSample,
    RagasEvaluator,
    SyntheticTestsetGenerator,
    triangulate,
)
from .heuristic_llm import HeuristicLLM
from .ingestion import IngestionPipeline, load_markdown
from .judges import LexicalEntailmentJudge, LLMEntailmentJudge, SupportJudge
from .llm import AnthropicLLM, LLMClient, ScriptedLLM
from .models import (
    Chunk,
    Citation,
    Document,
    RefusalReason,
    RetrievedChunk,
    VerifiedClaim,
)
from .pipeline import RAGPipeline
from .query_transform import (
    HyDETransformer,
    IdentityTransformer,
    MultiQueryTransformer,
    StepBackTransformer,
)
from .rerank import CohereReranker, CrossEncoderReranker, LexicalCrossScorer, Reranker
from .retrieval import TwoStageRetriever, reciprocal_rank_fusion
from .vectorstore import ChromaVectorStore, InMemoryVectorStore, VectorStore

__all__ = [
    "AnthropicLLM",
    "ChromaVectorStore",
    "Chunk",
    "Chunker",
    "Citation",
    "CohereReranker",
    "CrossEncoderReranker",
    "Document",
    "Embedder",
    "EnterpriseRAGConfig",
    "EnterpriseRAGPipeline",
    "EnterpriseRAGResponse",
    "EvalSample",
    "FixedSizeChunker",
    "HashingEmbedder",
    "HeuristicLLM",
    "HyDETransformer",
    "IdentityTransformer",
    "InMemoryVectorStore",
    "IngestionPipeline",
    "LLMClient",
    "LLMEntailmentJudge",
    "LLMError",
    "LexicalCrossScorer",
    "LexicalEntailmentJudge",
    "MarkdownStructureChunker",
    "MultiQueryTransformer",
    "RAGError",
    "RAGPipeline",
    "RagasEvaluator",
    "RecursiveCharacterChunker",
    "RefusalReason",
    "RerankError",
    "Reranker",
    "RetrievedChunk",
    "ScriptedLLM",
    "SemanticChunker",
    "SentenceTransformerEmbedder",
    "StepBackTransformer",
    "SupportJudge",
    "SyntheticTestsetGenerator",
    "TwoStageRetriever",
    "VectorStore",
    "VectorStoreError",
    "VerifiedClaim",
    "load_markdown",
    "reciprocal_rank_fusion",
    "triangulate",
]
