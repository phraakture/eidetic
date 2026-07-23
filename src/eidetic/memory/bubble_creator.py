"""Episodic bubble creation + connection wiring.

Encapsulates the bubble side of `MemoryService.add()` so the service stays
slim: takes a list of `EpisodicBubble` Pydantic instances, embeds them,
stores them, links them via the `ConnectionFinder`, and adds each to the
FAISS index. Does NOT commit — the caller owns the commit and the index
save so a multi-step `add()` stays atomic.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from eidetic.core.embedding import EmbeddingProvider
from eidetic.db.models.memory import Memory, MemoryType
from eidetic.memory.connection_finder import ConnectionFinder
from eidetic.memory.schemas import EpisodicBubble
from eidetic.utils.log import Timer, get_logger

log = get_logger("eidetic.bubble_creator")

if TYPE_CHECKING:
    from eidetic.core.vector import VectorStoreManager
    from eidetic.db.repository.unit_of_work import UnitOfWork


class BubbleCreator:
    """Creates episodic memories and wires their connections."""

    def __init__(
        self,
        embeddings: EmbeddingProvider,
        vector_store: VectorStoreManager,
        connection_finder: ConnectionFinder,
    ) -> None:
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.connection_finder = connection_finder

    async def create_bubbles(
        self,
        uow: UnitOfWork,
        bubbles: list[EpisodicBubble],
        *,
        conversation_id: int,
        session_id: int | None = None,
    ) -> list[Memory]:
        if not bubbles:
            return []
        log.info("bubble_creator.start", conversation_id=conversation_id, count=len(bubbles))
        created: list[Memory] = []

        texts = [b.text for b in bubbles if b.text.strip()]
        if not texts:
            return []

        from eidetic.core.embedding import EmbeddingRequest

        with Timer(
            log,
            "bubble_creator.embed_batch",
            conversation_id=conversation_id,
            count=len(texts),
        ):
            request = EmbeddingRequest(texts=texts, model=self.embeddings.model)
            response = await self.embeddings.embed(request)
            vectors = response.vectors

        if len(vectors) != len(texts):
            log.warning("bubble_creator.embed_mismatch", expected=len(texts), got=len(vectors))
            vectors = [await self.embeddings.embed_one(t) for t in texts]

        for bubble, vec in zip([b for b in bubbles if b.text.strip()], vectors, strict=False):
            memory = await uow.memories.create(
                conversation_id=conversation_id,
                memory_text=bubble.text,
                embedding=vec,
                memory_type=MemoryType.EPISODIC,
                importance=bubble.importance,
                occurred_at=datetime.now(UTC),
                session_id=session_id,
            )
            await self.vector_store.add(conversation_id, memory.id, vec)
            await self.connection_finder.find_and_link(uow, memory, conversation_id)
            created.append(memory)

        log.info("bubble_creator.done", conversation_id=conversation_id, created=len(created))
        return created


__all__ = ["BubbleCreator"]
