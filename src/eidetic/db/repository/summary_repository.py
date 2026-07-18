from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from eidetic.db.models.conversation_summary import ConversationSummary
from eidetic.db.repository.base import BaseRepository


class SummaryRepository(BaseRepository[ConversationSummary]):
    """Repository for `ConversationSummary` entities."""

    model = ConversationSummary

    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session)

    async def get_for_conversation(self, conversation_id: int) -> ConversationSummary | None:
        result = await self.session.execute(
            select(ConversationSummary).where(
                ConversationSummary.conversation_id == conversation_id
            )
        )
        return result.scalars().one_or_none()

    async def upsert(
        self,
        *,
        conversation_id: int,
        summary_text: str,
        message_count_at_summary: int,
    ) -> ConversationSummary:
        existing = await self.get_for_conversation(conversation_id)
        if existing is not None:
            existing.summary_text = summary_text
            existing.message_count_at_summary = message_count_at_summary
            existing.updated_at = datetime.now(UTC)
            await self.session.flush()
            return existing
        new = ConversationSummary(
            conversation_id=conversation_id,
            summary_text=summary_text,
            message_count_at_summary=message_count_at_summary,
            updated_at=datetime.now(UTC),
        )
        return await self.add(new)
