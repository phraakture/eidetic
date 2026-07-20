"""Bubble TTL: expire episodic memories older than the configured window.

Episodic memories are by definition time-bound. Without expiry they
accumulate forever, slowly drowning the FAISS index and the conversation's
search results. `BubbleExpirer` cleans them up: it soft-deletes bubbles
whose `occurred_at` is older than `ttl_days` and removes them from the
FAISS index.

The expirer is conservative — it never touches semantic memories and only
expires bubbles that are still active.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from sqlalchemy import select

from eidetic.db.models.memory import Memory
from eidetic.utils.log import get_logger

log = get_logger("eidetic.bubble_expirer")

if TYPE_CHECKING:
    from eidetic.core.vector import VectorStoreManager
    from eidetic.db.database import Database
    from eidetic.db.repository.unit_of_work import UnitOfWork


class BubbleExpirer:
    """Soft-deletes episodic bubbles older than `ttl_days` days."""

    def __init__(self, database: Database, vector_store: VectorStoreManager, ttl_days: int) -> None:
        self.database = database
        self.vector_store = vector_store
        self.ttl_days = int(ttl_days)

    async def expire(self, conversation_id: int | None = None) -> dict[str, int]:
        """Run expiry.

        Args:
            conversation_id: restrict to one conversation. If None, expires
                bubbles across all conversations.

        Returns:
            `{"conversation_id": ..., "expired_count": N}`.
        """
        if self.ttl_days <= 0:
            return {"conversation_id": conversation_id or 0, "expired_count": 0}

        log.info(
            "bubble_expirer.start",
            conversation_id=conversation_id,
            ttl_days=self.ttl_days,
        )
        cutoff = datetime.now(UTC) - timedelta(days=self.ttl_days)
        expired_count = 0
        affected_conversations: set[int] = set()

        async with UnitOfWork(self.database.session_factory) as uow:
            stmt = select(Memory).where(
                Memory.is_active == True,  # noqa: E712
                Memory.is_episodic == True,  # noqa: E712
                Memory.occurred_at.is_not(None),
                Memory.occurred_at < cutoff,
            )
            if conversation_id is not None:
                stmt = stmt.where(Memory.conversation_id == conversation_id)
            result = await uow.session_unsafe.execute(stmt)
            bubbles = list(result.scalars().all())

            for bubble in bubbles:
                bubble.is_active = False
                bubble.updated_at = datetime.now(UTC)
                await self.vector_store.remove(bubble.conversation_id, bubble.id)
                expired_count += 1
                affected_conversations.add(bubble.conversation_id)

            await uow.commit()

        for cid in affected_conversations:
            await self.vector_store.save(cid)

        log.info("bubble_expirer.done", expired_count=expired_count)
        return {"conversation_id": conversation_id or 0, "expired_count": expired_count}


__all__ = ["BubbleExpirer"]
