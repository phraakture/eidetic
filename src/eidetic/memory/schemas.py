"""Pydantic schemas for memory pipeline I/O.

These models are the canonical shapes that flow between the extraction /
classification stages and the persistence layer. Keeping them in one module
makes the contract between stages explicit and gives us single-line
validation everywhere.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class SemanticFact(BaseModel):
    """A stable long-term truth about the user."""

    text: str = Field(..., min_length=1, description="The fact, starting with 'User'")

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("semantic fact text cannot be empty")
        return v


class EpisodicBubble(BaseModel):
    """A time-bound moment worth remembering."""

    text: str = Field(..., min_length=1, description="The bubble, starting with 'User'")
    importance: float = Field(0.5, ge=0.0, le=1.0, description="0.0-1.0 significance score")

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("bubble text cannot be empty")
        return v

    @field_validator("importance")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return max(0.0, min(1.0, float(v)))


class ExtractionResult(BaseModel):
    """Output of the extraction stage."""

    semantic: list[SemanticFact] = Field(default_factory=list)
    bubbles: list[EpisodicBubble] = Field(default_factory=list)


class ToolAction(BaseModel):
    """One LLM-decided action for a candidate semantic fact.

    `action` is one of ADD / UPDATE / REPLACE / NOOP. `memory_id` is required
    for UPDATE / REPLACE / DELETE and must be null for ADD / NOOP. `text` is
    the text to store for ADD / UPDATE / REPLACE and should be null for NOOP.
    """

    action: Literal["ADD", "UPDATE", "REPLACE", "DELETE", "NOOP"]
    memory_id: int | None = None
    text: str | None = None

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None


class SearchResultHit(BaseModel):
    """One row in a memory search response."""

    memory_id: int
    memory: str
    type: Literal["semantic", "bubble", "connected"]
    occurred_at: str | None = None
    score: float = 0.0
    connections: list[int] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[SearchResultHit]


__all__ = [
    "SemanticFact",
    "EpisodicBubble",
    "ExtractionResult",
    "ToolAction",
    "SearchResultHit",
    "SearchResponse",
]
