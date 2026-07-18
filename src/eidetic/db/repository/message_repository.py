from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from eidetic.db.models.message import Message, SenderEnum
from eidetic.db.repository.base import BaseRepository


class MessageRepository(BaseRepository[Message]):
    """Repository for `Message` entities."""

    model = Message

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def add_message(
        self,
        conversation_id: int,
        sender: SenderEnum,
        message_text: str,
    ) -> Message:
        return await self.add(
            Message(
                conversation_id=conversation_id,
                sender=sender,
                message_text=message_text,
            )
        )

    async def list_for_conversation(
        self,
        conversation_id: int,
        *,
        limit: int = 100,
        offset: int = 0,
        ascending: bool = True,
    ) -> list[Message]:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .limit(limit)
            .offset(offset)
        )
        if ascending:
            stmt = stmt.order_by(Message.timestamp.asc())
        else:
            stmt = stmt.order_by(Message.timestamp.desc())
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count_for_conversation(self, conversation_id: int) -> int:
        result = await self.session.execute(
            select(Message).where(Message.conversation_id == conversation_id)
        )
        return len(list(result.scalars().all()))

    async def recent_for_conversation(
        self,
        conversation_id: int,
        *,
        limit: int = 10,
    ) -> list[Message]:
        """Most-recent `limit` messages, returned in chronological order."""
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.timestamp.desc())
            .limit(limit)
        )
        msgs = list(result.scalars().all())
        msgs.reverse()
        return msgs
