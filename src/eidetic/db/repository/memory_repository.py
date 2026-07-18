from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from eidetic.db.models.memory import Memory, MemoryType
from eidetic.db.repository.base import BaseRepository


class MemoryRepository(BaseRepository[Memory]):
    """Repository for `Memory` entities (semantic + episodic)."""

    model = Memory

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def create(
        self,
        *,
        conversation_id: int,
        memory_text: str,
        embedding: list[float] | None = None,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        importance: float = 0.5,
        occurred_at: datetime | None = None,
        session_id: int | None = None,
        memory_metadata: dict[str, object] | None = None,
        is_active: bool = True,
    ) -> Memory:
        memory = Memory(
            conversation_id=conversation_id,
            memory_text=memory_text,
            embedding=embedding,
            memory_type=memory_type,
            importance=importance,
            occurred_at=occurred_at,
            session_id=session_id,
            memory_metadata=memory_metadata,
            is_active=is_active,
            is_episodic=(memory_type == MemoryType.EPISODIC),
        )
        return await self.add(memory)

    async def get_active(self, memory_id: int) -> Memory | None:
        mem = await self.get(memory_id)
        if mem is None or not mem.is_active:
            return None
        return mem

    async def list_actives_for_conversation(
        self,
        conversation_id: int,
        *,
        memory_type: MemoryType | None = None,
        limit: int | None = None,
    ) -> list[Memory]:
        stmt = select(Memory).where(
            Memory.conversation_id == conversation_id,
            Memory.is_active == True,  # noqa: E712
        )
        if memory_type is not None:
            stmt = stmt.where(Memory.memory_type == memory_type)
        if limit is not None:
            stmt = stmt.limit(limit)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def soft_delete(self, memory_id: int) -> Memory | None:
        mem = await self.get(memory_id)
        if mem is None:
            return None
        mem.is_active = False
        mem.updated_at = datetime.now(UTC)
        await self.session.flush()
        return mem

    async def get_by_ids(self, ids: list[int]) -> list[Memory]:
        if not ids:
            return []
        result = await self.session.execute(select(Memory).where(Memory.id.in_(ids)))
        return list(result.scalars().all())

    async def list_with_embeddings_for_conversation(self, conversation_id: int) -> list[Memory]:
        """Active memories that have an embedding, for FAISS rebuild."""
        result = await self.session.execute(
            select(Memory).where(
                Memory.conversation_id == conversation_id,
                Memory.is_active == True,  # noqa: E712
                Memory.embedding.is_not(None),
            )
        )
        return list(result.scalars().all())

    async def update_text(
        self,
        memory_id: int,
        new_text: str,
        new_embedding: list[float] | None = None,
    ) -> Memory | None:
        mem = await self.get(memory_id)
        if mem is None:
            return None
        mem.memory_text = new_text
        if new_embedding is not None:
            mem.embedding = new_embedding
        mem.updated_at = datetime.now(UTC)
        await self.session.flush()
        return mem
