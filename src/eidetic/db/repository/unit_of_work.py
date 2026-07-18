from __future__ import annotations

from typing import Self

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from eidetic.db.repository.conversation_repository import ConversationRepository
from eidetic.db.repository.memory_repository import MemoryRepository
from eidetic.db.repository.message_repository import MessageRepository
from eidetic.db.repository.summary_repository import SummaryRepository


class UnitOfWork:
    """Unit of Work: owns one AsyncSession and exposes repositories.

    Usage::

        async with UnitOfWork(db.session) as uow:
            conv = await uow.conversations.create()
            await uow.messages.add_message(conv.id, SenderEnum.USER, "hi")
            await uow.commit()

    If the body raises or `commit()` is never called, the session is rolled
    back on exit, so partial writes never persist.
    """

    conversations: ConversationRepository
    messages: MessageRepository
    memories: MemoryRepository
    summaries: SummaryRepository

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self.session: AsyncSession | None = None

    async def __aenter__(self) -> Self:
        self.session = self._session_factory()
        self.conversations = ConversationRepository(self.session)
        self.messages = MessageRepository(self.session)
        self.memories = MemoryRepository(self.session)
        self.summaries = SummaryRepository(self.session)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object | None,
    ) -> None:
        if self.session is None:
            return
        try:
            if exc_type is not None and self.session.in_transaction():
                await self.session.rollback()
        finally:
            await self.session.close()
            self.session = None

    async def commit(self) -> None:
        await self.session_unsafe.commit()

    async def rollback(self) -> None:
        await self.session_unsafe.rollback()

    @property
    def is_open(self) -> bool:
        return self.session is not None and self.session.is_active

    @property
    def session_unsafe(self) -> AsyncSession:
        """The session, asserting we're inside the `async with` block.

        The state-machine nature of context managers means `session` is
        stored as `AsyncSession | None`; inside the block it's always set.
        Use this property to get a non-Optional view, or use the
        repositories which already know to unwrap it.
        """
        if self.session is None:
            raise RuntimeError("UnitOfWork used outside of `async with` block")
        return self.session
