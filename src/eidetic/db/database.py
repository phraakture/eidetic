from __future__ import annotations

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from eidetic.config import EideticSettings
from eidetic.db.base import Base


class Database:
    """Owns the async engine and session factory.

    Construct one per process (or per test) and pass it down explicitly.
    No global singletons — settings live inside this instance.
    """

    __slots__ = ("settings", "engine", "session_factory", "_closed")

    def __init__(
        self, settings: EideticSettings | None = None, *, echo: bool | None = None
    ) -> None:
        self.settings = settings or EideticSettings()
        url = self.settings.resolved_database_url

        connect_args: dict[str, object] = {}
        if self.settings.is_sqlite:
            connect_args["check_same_thread"] = False

        self.engine: AsyncEngine = create_async_engine(
            url,
            echo=self.settings.debug if echo is None else echo,
            connect_args=connect_args,
            pool_pre_ping=True,
            future=True,
        )
        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
            autoflush=False,
            class_=AsyncSession,
        )
        self._closed = False

    def session(self) -> AsyncSession:
        """Create a new async session. Caller is responsible for closing it."""
        return self.session_factory()

    async def create_all(self) -> None:
        """Create all tables. Use for dev/tests; in prod use Alembic migrations."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def drop_all(self) -> None:
        """Drop all tables. Use for tests only."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)

    async def dispose(self) -> None:
        if not self._closed:
            await self.engine.dispose()
            self._closed = True


_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def _get_engine(settings: EideticSettings | None) -> AsyncEngine:
    global _engine
    if _engine is None:
        s = settings or EideticSettings()
        connect_args: dict[str, object] = {}
        if s.is_sqlite:
            connect_args["check_same_thread"] = False
        _engine = create_async_engine(
            s.resolved_database_url,
            echo=s.debug,
            connect_args=connect_args,
            pool_pre_ping=True,
            future=True,
        )
    return _engine


def get_session_factory(
    settings: EideticSettings | None = None,
) -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            _get_engine(settings),
            expire_on_commit=False,
            autoflush=False,
            class_=AsyncSession,
        )
    return _session_factory


def reset_engine_cache() -> None:
    """Clear the module-level engine cache. Useful for tests."""
    global _engine, _session_factory
    _engine = None
    _session_factory = None
