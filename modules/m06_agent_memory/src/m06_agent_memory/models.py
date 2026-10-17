"""Pydantic v2 data models shared by every memory component.

The models are deliberately storage-agnostic: the SQLite layer converts rows
into these objects and back, so the rest of the system never touches a raw
``sqlite3.Row``.
"""

from __future__ import annotations

import re
import time
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal["user", "assistant", "system", "tool"]

_WS = re.compile(r"\s+")


def normalize_token(value: str) -> str:
    """Canonicalize a subject/predicate: lowercase, snake_case, no punctuation."""
    cleaned = re.sub(r"[^a-z0-9_ ]+", "", value.strip().lower())
    return _WS.sub("_", cleaned).strip("_")


def fact_text(subject: str, predicate: str, obj: str) -> str:
    """The single canonical text form of a triple; embeddings are computed from it."""
    return f"{subject.replace('_', ' ')} {predicate.replace('_', ' ')} {obj}"


#: Document expansion for lexical embedders: each predicate is embedded together
#: with the words people use when *asking* about it ("where does she live" must
#: reach `location = denver` although no token overlaps). Semantic embedders do
#: not need this, but it is harmless for them.
PREDICATE_GLOSSES: dict[str, str] = {
    "name": "name called nickname who",
    "location": "lives live living city based home where",
    "occupation": "occupation job work role profession career",
    "prefers": "prefers likes enjoys preference",
    "dislikes": "dislikes hates avoid preference",
    "allergic_to": "allergy allergic food avoid health",
    "avoids_food": "food eat avoid diet",
    "diet": "diet food eat vegetarian vegan",
    "budget": "budget money cost spend price",
    "timezone": "timezone time zone schedule hours",
    "speaks": "speaks language languages",
    "must": "constraint requirement must limit",
}


def embedding_text(subject: str, predicate: str, obj: str) -> str:
    """Text actually embedded for a fact: canonical form plus predicate gloss."""
    gloss = PREDICATE_GLOSSES.get(predicate)
    if gloss is None and predicate.startswith("favorite_"):
        gloss = "favorite best preference"
    base = fact_text(subject, predicate, obj)
    return f"{base} ({gloss})" if gloss else base


class Cardinality(StrEnum):
    """Whether a (subject, predicate) key holds one value or a set of values."""

    ONE = "one"  # name, city, budget: a new value supersedes the old one
    MANY = "many"  # preferences, constraints: values accumulate


class ChatMessage(BaseModel):
    """One persisted conversation turn."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    session_id: str
    role: Role
    content: str
    tokens: int = Field(ge=0)
    created_at: float = Field(default_factory=time.time)


class Summary(BaseModel):
    """A rolling (possibly hierarchical) summary of compacted messages."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    session_id: str
    level: int = Field(ge=0, description="0 = summary of raw turns, 1+ = summary of summaries")
    content: str
    tokens: int = Field(ge=0)
    covers_through_message_id: int = Field(ge=0)
    created_at: float = Field(default_factory=time.time)


class FactCandidate(BaseModel):
    """A fact proposed by an extractor, before it is persisted.

    This is also the JSON schema handed to Claude's structured outputs, so it
    only contains plain, schema-friendly field types.
    """

    subject: str = Field(min_length=1, max_length=64, description="Entity the fact is about, usually 'user'.")
    predicate: str = Field(min_length=1, max_length=64, description="snake_case relation, e.g. name, prefers, allergic_to.")
    object: str = Field(min_length=1, max_length=256, description="The value, short and canonical.")
    cardinality: Cardinality = Field(description="'one' if a new value replaces the old one, 'many' if values accumulate.")
    confidence: float = Field(ge=0.0, le=1.0, default=0.9)

    @field_validator("subject", "predicate")
    @classmethod
    def _canonical(cls, value: str) -> str:
        canon = normalize_token(value)
        if not canon:
            raise ValueError("subject/predicate must contain at least one alphanumeric character")
        return canon

    @field_validator("object")
    @classmethod
    def _strip_object(cls, value: str) -> str:
        cleaned = _WS.sub(" ", value).strip().strip(".,;:!?").strip()
        if not cleaned:
            raise ValueError("object must not be empty")
        return cleaned


class FactExtraction(BaseModel):
    """Structured-output envelope returned by the fact extractor."""

    facts: list[FactCandidate] = Field(default_factory=list)


class SummaryOutput(BaseModel):
    """Structured-output envelope returned by the summarizer."""

    summary: str = Field(min_length=1)


class Fact(BaseModel):
    """A persisted entity triple scoped to one user."""

    model_config = ConfigDict(frozen=True)

    id: int
    user_id: str
    subject: str
    predicate: str
    object: str
    cardinality: Cardinality
    confidence: float
    source_session: str | None
    source_message_id: int | None
    created_at: float
    updated_at: float

    def as_text(self) -> str:
        """Natural-language rendering used for embedding and prompt injection."""
        return fact_text(self.subject, self.predicate, self.object)

    def embedding_text(self) -> str:
        return embedding_text(self.subject, self.predicate, self.object)


class ScoredFact(BaseModel):
    """A fact returned from vector recall together with its cosine score."""

    model_config = ConfigDict(frozen=True)

    fact: Fact
    score: float


class ContextWindow(BaseModel):
    """What the agent actually sends to the model on the next turn."""

    summary: str | None
    messages: list[ChatMessage]
    tokens: int
    budget: int
    emergency_trimmed: int = Field(default=0, description="Messages dropped from the view (not the DB) to fit the budget.")

    @property
    def utilization(self) -> float:
        return self.tokens / self.budget if self.budget else 0.0


class NodeStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ExecutionNode(BaseModel):
    """One node of an agent execution tree (thought, tool call, sub-agent...)."""

    node_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    parent_id: str | None = None
    kind: str = Field(min_length=1, description="e.g. 'plan', 'tool_call', 'observation', 'subagent'")
    status: NodeStatus = NodeStatus.PENDING
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    children: list[ExecutionNode] = Field(default_factory=list)
