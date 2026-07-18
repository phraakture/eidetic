"""Factory helpers for assembling a fully-wired `MemoryService`."""

from __future__ import annotations

from eidetic.config import EideticSettings
from eidetic.core.embedding import EmbeddingProvider, build_embedding_provider
from eidetic.core.http import HttpTransport
from eidetic.core.llm import LLMProvider, build_llm_provider
from eidetic.core.vector import DEFAULT_DIMS, VectorStoreManager
from eidetic.db.database import Database
from eidetic.memory.pipeline.classifier import ToolClassifier
from eidetic.memory.pipeline.extractor import Extractor
from eidetic.memory.service import MemoryService


def build_memory_service(
    settings: EideticSettings | None = None,
    *,
    database: Database | None = None,
    embeddings: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
    vector_store: VectorStoreManager | None = None,
    embedding_transport: HttpTransport | None = None,
    llm_transport: HttpTransport | None = None,
) -> MemoryService:
    """Construct a fully wired `MemoryService` from settings.

    Any component passed explicitly wins; the rest are built from
    `EideticSettings`. Useful for production wiring as well as test
    injection (pass a mock transport to use a mock LLM).
    """
    s = settings or EideticSettings()

    db = database or Database(s)
    emb = embeddings or build_embedding_provider(s, transport=embedding_transport)
    llm_client = llm or build_llm_provider(s, transport=llm_transport)
    vs = vector_store or VectorStoreManager(dimension=DEFAULT_DIMS)

    extractor = Extractor(llm_client)
    classifier = ToolClassifier(llm_client)

    return MemoryService(
        database=db,
        embeddings=emb,
        llm=llm_client,
        vector_store=vs,
        extractor=extractor,
        classifier=classifier,
        vector_dim=DEFAULT_DIMS,
    )


__all__ = ["build_memory_service"]
