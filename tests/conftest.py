"""Shared fixtures for Eidetic tests.

Provides:
- MockLLM / MockEmbeddings — return canned responses, no network calls.
- In-memory SQLite database with all tables created.
- A factory to build a fully wired MemoryService with mocks.
- A real FAISS VectorStoreManager (in-memory, no disk I/O).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest_asyncio

from eidetic.core.embedding import EmbeddingProvider, EmbeddingRequest, EmbeddingResponse
from eidetic.core.llm import LLMMessage, LLMProvider, LLMRequest, LLMResponse
from eidetic.core.vector import VectorStoreManager
from eidetic.db.database import Database
from eidetic.memory.factory import build_memory_service
from eidetic.memory.service import MemoryService

# ---------------------------------------------------------------------------
# Mock providers
# ---------------------------------------------------------------------------

VECTOR_DIM = 8  # small dimension for tests


class MockLLM(LLMProvider):
    """Returns canned JSON responses.

    Set `canned` for a single response, or `canned_queue` for a sequence
    (consumed FIFO). If both are set, `canned_queue` takes priority.
    """

    model = "test-model"

    def __init__(self) -> None:
        self.canned: str = "{}"
        self.canned_queue: list[str] | None = None
        self.call_count: int = 0
        self.last_messages: list[LLMMessage] | None = None
        self.last_kwargs: dict[str, Any] | None = None

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.call_count += 1
        self.last_messages = request.messages
        self.last_kwargs = request.model_dump(exclude={"messages", "model"})
        content = self.canned_queue.pop(0) if self.canned_queue else self.canned
        return LLMResponse(model=self.model, content=content)


class MockEmbeddings(EmbeddingProvider):
    """Returns zero-vectors of `dims` length. Set `canned` to override."""

    model = "test-embed"
    dims = VECTOR_DIM

    def __init__(self) -> None:
        self.canned: list[list[float]] | None = None

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        if self.canned is not None:
            vectors = self.canned
        else:
            vectors = [[0.0] * self.dims for _ in request.texts]
        return EmbeddingResponse(model=self.model, vectors=vectors, dims=self.dims)


# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def db() -> AsyncGenerator[Database, None]:
    """In-memory SQLite with all tables created."""
    from eidetic.config import EideticSettings

    # Create settings pointing to in-memory SQLite
    settings = EideticSettings(database_url="sqlite+aiosqlite://")
    database = Database(settings, echo=False)
    await database.create_all()
    yield database
    await database.dispose()


@pytest_asyncio.fixture
async def in_db_engine(db: Database) -> Any:
    return db.engine


@pytest_asyncio.fixture
async def vector_store() -> AsyncGenerator[VectorStoreManager, None]:
    """In-memory FAISS index (no disk persistence)."""
    vs = VectorStoreManager(dimension=VECTOR_DIM, root_dir="/tmp/eidetic_test_faiss")
    yield vs
    # clean up
    from contextlib import suppress

    for p in Path("/tmp/eidetic_test_faiss").glob("*"):
        p.unlink(missing_ok=True)
    with suppress(OSError):
        Path("/tmp/eidetic_test_faiss").rmdir()


# ---------------------------------------------------------------------------
# MemoryService fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
def mock_llm() -> MockLLM:
    return MockLLM()


@pytest_asyncio.fixture
def mock_embeddings() -> MockEmbeddings:
    return MockEmbeddings()


@pytest_asyncio.fixture
async def memory_service(
    db: Database,
    mock_llm: MockLLM,
    mock_embeddings: MockEmbeddings,
    vector_store: VectorStoreManager,
) -> MemoryService:
    """A fully wired MemoryService with mocks + real FAISS + real SQLite."""
    return build_memory_service(
        database=db,
        embeddings=mock_embeddings,
        llm=mock_llm,
        vector_store=vector_store,
    )


# ---------------------------------------------------------------------------
# Helper: extract IDs from ADD actions
# ---------------------------------------------------------------------------


def add_action_ids(result: Any) -> list[int]:
    """Return memory_ids created by ADD actions in an AddResult."""
    ids: list[int] = []
    for a in result.semantic_actions:
        if a.action == "ADD" and a.memory_id is not None:
            ids.append(a.memory_id)
    return ids
