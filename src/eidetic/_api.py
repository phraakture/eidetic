from __future__ import annotations

from typing import Any

from eidetic.config import EideticSettings
from eidetic.db.database import Database
from eidetic.memory.factory import build_memory_service
from eidetic.memory.schemas import SearchResponse
from eidetic.memory.service import AddResult, MemoryService

_settings: EideticSettings | None = None


def configure(**kwargs: Any) -> None:
    """Set global configuration.

    Accepts the same keyword arguments as the ``EIDETIC_*`` environment
    variables (without the ``EIDETIC_`` prefix).  Call once before creating
    a ``Memory`` instance.  If ``configure()`` is never called the library
    reads exclusively from environment variables / ``.env`` file.

    Example::

        from eidetic import configure

        configure(
            openai_api_key="sk-...",
            llm_model="gpt-4o-mini",
        )
    """
    global _settings
    _settings = EideticSettings(**kwargs)


def _get_settings() -> EideticSettings:
    return _settings if _settings is not None else EideticSettings()


async def create_table(*, settings: EideticSettings | None = None) -> None:
    """Create all database tables defined by the ORM models.

    Idempotent — safe to call repeatedly.  Intended for development and
    simple deployments; production deployments should use Alembic migrations.
    """
    s = settings or _get_settings()
    db = Database(s)
    try:
        await db.create_all()
    finally:
        await db.dispose()


class Memory:
    """High-level memory interface for AI conversations.

    Construct once and reuse::

        from eidetic import configure, Memory

        configure(openai_api_key="sk-...")
        memory = Memory()

        result = await memory.add(
            messages=[
                {"role": "user", "content": "Hi, I'm Alice"},
                {"role": "assistant", "content": "Nice to meet you!"},
            ],
            conversation_id=1,
        )
    """

    def __init__(self, settings: EideticSettings | None = None) -> None:
        s = settings or _get_settings()
        self._service: MemoryService = build_memory_service(s)

    async def add(
        self,
        messages: list[dict[str, str]],
        conversation_id: int,
    ) -> dict[str, list[str]]:
        """Extract semantic facts and bubbles from one conversation turn.

        Returns ``{"semantic": [...], "bubbles": [...]}`` with the texts
        of extracted items.
        """
        r: AddResult = await self._service.add(
            messages=messages,
            conversation_id=conversation_id,
        )
        semantic: list[str] = [
            (a.text or "")
            for a in r.semantic_actions
            if a.action in ("ADD", "UPDATE", "REPLACE") and a.text
        ]
        bubbles: list[str] = [b.text for b in r.bubbles]
        return {"semantic": semantic, "bubbles": bubbles}

    async def search(
        self,
        query: str,
        conversation_id: int,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Search stored memories by semantic similarity.

        Returns::

            {
                "query": "...",
                "results": [
                    {
                        "memory_id": 1,
                        "memory": "User loves Python",
                        "type": "semantic",
                        "score": 0.89,
                        "occurred_at": None,
                        "connections": [],
                    },
                    ...
                ],
            }
        """
        r: SearchResponse = await self._service.search(
            query=query,
            conversation_id=conversation_id,
            limit=limit,
        )
        return {
            "query": r.query,
            "results": [
                {
                    "memory_id": h.memory_id,
                    "memory": h.memory,
                    "type": h.type,
                    "score": h.score,
                    "occurred_at": h.occurred_at,
                    "connections": h.connections,
                }
                for h in r.results
            ],
        }

    async def update(self, memory_id: int, text: str) -> dict[str, Any]:
        """Replace the text of an existing memory.

        Returns ``{"updated": True, "memory_id": ..., "text": "..."}`` or
        ``{"updated": False}`` if the memory was not found.
        """
        memory = await self._service.update(memory_id=memory_id, text=text)
        if memory is None:
            return {"updated": False}
        return {
            "updated": True,
            "memory_id": memory.id,
            "text": memory.memory_text,
        }

    async def delete(self, memory_id: int) -> dict[str, Any]:
        """Soft-delete a memory.

        Returns ``{"deleted_memory_id": ...}`` or raises ``ValueError`` if
        the memory does not exist.
        """
        return await self._service.delete(memory_id=memory_id)
