from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from eidetic.db.models.conversation import Conversation
from eidetic.db.repository.base import BaseRepository


class ConversationRepository(BaseRepository[Conversation]):
    """Repository for `Conversation` entities."""

    model = Conversation

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def create(self) -> Conversation:
        return await self.add(Conversation())
