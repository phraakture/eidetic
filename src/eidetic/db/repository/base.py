from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from eidetic.db.base import Base


class BaseRepository[ModelT: Base]:
    """Common async CRUD operations bound to one session.

    All write operations DO NOT commit. The caller (Unit of Work or service)
    is responsible for flushing + committing so that multi-step workflows
    stay atomic.
    """

    model: type[ModelT]

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    async def get(self, id_: int) -> ModelT | None:
        return await self.session.get(self.model, id_)

    async def list(self, limit: int = 100, offset: int = 0) -> list[ModelT]:
        result = await self.session.execute(select(self.model).limit(limit).offset(offset))
        return list(result.scalars().all())

    # ------------------------------------------------------------------
    # Write (no commit)
    # ------------------------------------------------------------------
    async def add(self, entity: ModelT) -> ModelT:
        self.session.add(entity)
        await self.session.flush()
        await self.session.refresh(entity)
        return entity

    async def delete(self, entity: ModelT) -> None:
        await self.session.delete(entity)
        await self.session.flush()

    async def refresh(self, entity: ModelT) -> None:
        await self.session.refresh(entity)
