from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

from eidetic.core.vector.store import (
    DEFAULT_DIMS,
    FaissVectorStore,
    VectorStoreError,
    VectorStoreExistsError,
    VectorStoreNotFoundError,
)


class VectorStoreManager:
    """Owns one `FaissVectorStore` per conversation, with locking + persistence.

    Each conversation's store is protected by its own `asyncio.Lock` so that
    concurrent search/add/update operations on the same conversation never
    race. CPU-bound FAISS operations are dispatched to a thread via
    `asyncio.to_thread` so the event loop is never blocked.

    Persistence layout::

        <root>/<conversation_id>.faiss    # FAISS index
        <root>/<conversation_id>.map.json # id<->row mappings + dimension
    """

    def __init__(
        self,
        *,
        root_dir: str | Path | None = None,
        dimension: int = DEFAULT_DIMS,
    ) -> None:
        self.dimension = dimension
        self.root = (
            Path(root_dir) if root_dir is not None else (Path.home() / ".eidetic" / "indexes")
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self._stores: dict[int, FaissVectorStore] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    # ------------------------------------------------------------------
    # Lock helpers
    # ------------------------------------------------------------------
    def _lock_for(self, conversation_id: int) -> asyncio.Lock:
        if conversation_id not in self._locks:
            self._locks[conversation_id] = asyncio.Lock()
        return self._locks[conversation_id]

    def _path_for(self, conversation_id: int) -> Path:
        return self.root / f"conv_{conversation_id}"

    async def get_store(self, conversation_id: int) -> FaissVectorStore:
        """Return the cached store for `conversation_id`, lazily loading from disk.

        Acquires the per-conversation lock. Callers that already hold the lock
        should call `_get_store_unlocked` instead to avoid a non-reentrant
        deadlock with `asyncio.Lock`.
        """
        async with self._lock_for(conversation_id):
            return self._get_store_unlocked(conversation_id)

    def _get_store_unlocked(self, conversation_id: int) -> FaissVectorStore:
        """Return the cached store. Caller MUST already hold the lock."""
        if conversation_id in self._stores:
            return self._stores[conversation_id]
        store = FaissVectorStore(dimension=self.dimension)
        store.load(self._path_for(conversation_id))
        self._stores[conversation_id] = store
        return self._stores[conversation_id]

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------
    async def add(self, conversation_id: int, memory_id: int, embedding: list[float]) -> None:
        async with self._lock_for(conversation_id):
            store = self._get_store_unlocked(conversation_id)
            await asyncio.to_thread(store.add, memory_id, embedding)

    async def add_many(
        self,
        conversation_id: int,
        items: list[tuple[int, list[float]]],
    ) -> None:
        if not items:
            return
        async with self._lock_for(conversation_id):
            store = self._get_store_unlocked(conversation_id)
            await asyncio.to_thread(store.add_many, items)

    async def update(self, conversation_id: int, memory_id: int, embedding: list[float]) -> None:
        async with self._lock_for(conversation_id):
            store = self._get_store_unlocked(conversation_id)
            try:
                await asyncio.to_thread(store.update, memory_id, embedding)
            except VectorStoreNotFoundError:
                # If the id isn't in the index (e.g. after a cold start with an
                # out-of-date index file), just add it.
                await asyncio.to_thread(store.add, memory_id, embedding)

    async def remove(self, conversation_id: int, memory_id: int) -> None:
        async with self._lock_for(conversation_id):
            store = self._get_store_unlocked(conversation_id)
            with contextlib.suppress(VectorStoreNotFoundError):
                await asyncio.to_thread(store.remove, memory_id)

    async def search(
        self,
        conversation_id: int,
        query_embedding: list[float],
        k: int = 10,
    ) -> list[dict[str, Any]]:
        async with self._lock_for(conversation_id):
            store = self._get_store_unlocked(conversation_id)
            return await asyncio.to_thread(store.search, query_embedding, k)

    async def count(self, conversation_id: int) -> int:
        store = self._get_store_unlocked(conversation_id)
        return store.count

    async def rebuild(self, conversation_id: int, items: list[tuple[int, list[float]]]) -> int:
        """Replace the entire index for a conversation from `items`.

        Each item is `(memory_id, embedding)`. Returns the resulting count.
        """
        async with self._lock_for(conversation_id):
            store = FaissVectorStore(dimension=self.dimension)
            await asyncio.to_thread(store.add_many, items)
            self._stores[conversation_id] = store
            return store.count

    async def compact(self, conversation_id: int) -> int:
        """Drop soft-deleted rows from a conversation's index. Returns new count."""
        async with self._lock_for(conversation_id):
            store = self._get_store_unlocked(conversation_id)
            return await asyncio.to_thread(store.rebuild)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    async def save(self, conversation_id: int) -> None:
        store = self._stores.get(conversation_id)
        if store is None:
            return
        await asyncio.to_thread(store.save, self._path_for(conversation_id))

    async def save_all(self) -> None:
        for cid in list(self._stores.keys()):
            await self.save(cid)

    async def delete_persisted(self, conversation_id: int) -> None:
        """Remove on-disk index files for a conversation (does not touch cache)."""
        path = self._path_for(conversation_id)
        await asyncio.to_thread(_safe_unlink, f"{path}.faiss")
        await asyncio.to_thread(_safe_unlink, f"{path}.map.json")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def cache_keys(self) -> list[int]:
        return list(self._stores.keys())

    def clear_cache(self) -> None:
        """Drop all in-memory stores (next access reloads from disk)."""
        self._stores.clear()
        self._locks.clear()


def _safe_unlink(path: str) -> None:
    with contextlib.suppress(Exception):
        Path(path).unlink(missing_ok=True)


__all__ = [
    "VectorStoreManager",
    "DEFAULT_DIMS",
    "VectorStoreError",
    "VectorStoreExistsError",
    "VectorStoreNotFoundError",
]
