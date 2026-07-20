"""Connection finder: link episodic bubbles to related memories via FAISS.

When a bubble is created, we search the conversation's FAISS index for other
memories that are semantically close. The bubble gets a
`memory_metadata["connections"]["bubble_ids"]` list of those neighbours and
a parallel `scores` dict so callers can see how strong each link is. The
link is bidirectional — each connected memory also gets the bubble added
to its own connection list, so a future search for the bubble surfaces the
fact and vice versa.

The finder is decoupled from the SQLAlchemy layer — it reads memories via
the `MemoryRepository` and writes back through it. It uses the async
`VectorStoreManager` for similarity search.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from eidetic.core.vector import VectorStoreManager
from eidetic.db.models.memory import Memory
from eidetic.utils.log import Timer, get_logger

log = get_logger("eidetic.connection_finder")

if TYPE_CHECKING:
    from eidetic.db.repository.unit_of_work import UnitOfWork


def _connections_meta(mem: Memory) -> dict[str, object]:
    meta = mem.memory_metadata or {}
    conns = meta.get("connections")
    if not isinstance(conns, dict):
        conns = {"bubble_ids": [], "scores": {}}
    else:
        conns.setdefault("bubble_ids", [])
        conns.setdefault("scores", {})
        if not isinstance(conns["bubble_ids"], list):
            conns["bubble_ids"] = list(conns["bubble_ids"])
        if not isinstance(conns["scores"], dict):
            conns["scores"] = dict(conns["scores"])
    meta["connections"] = conns
    return meta


class ConnectionFinder:
    """Link a new bubble to existing memories via FAISS similarity.

    Stateless beyond its config — safe to share across conversations.
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        *,
        threshold: float = 0.6,
        max_connections: int = 5,
    ) -> None:
        self.vector_store = vector_store
        self.threshold = float(threshold)
        self.max_connections = int(max_connections)

    async def find_and_link(
        self,
        uow: UnitOfWork,
        bubble: Memory,
        conversation_id: int,
    ) -> list[int]:
        """Find connections for `bubble`, persist bidirectional links.

        Returns the list of memory IDs the bubble was linked to (excluding
        the bubble itself). Side effects: mutates `bubble.memory_metadata`
        and the connected memories' `memory_metadata` in the current
        session, but does NOT commit — the caller owns the commit.
        """
        if bubble.embedding is None:
            return []

        log.debug("connection_finder.search", conversation_id=conversation_id, bubble_id=bubble.id)
        budget = max(self.max_connections * 2, 4)
        with Timer(log, "connection_finder.faiss_search", conversation_id=conversation_id):
            results = await self.vector_store.search(
                conversation_id, list(bubble.embedding), k=budget
            )
        candidates = [
            (r["memory_id"], float(r["score"]))
            for r in results
            if r["memory_id"] != bubble.id and float(r["score"]) >= self.threshold
        ][: self.max_connections]
        if not candidates:
            log.debug("connection_finder.no_candidates", bubble_id=bubble.id)
            return []

        other_ids = [cid for cid, _ in candidates]
        others = await uow.memories.get_by_ids(other_ids)
        others_by_id = {m.id: m for m in others if m.is_active and m.id != bubble.id}

        # Forward link: bubble -> others
        bubble_meta = _connections_meta(bubble)
        bubble_conns = bubble_meta["connections"]
        assert isinstance(bubble_conns, dict)
        bubble_ids = bubble_conns["bubble_ids"]
        bubble_scores = bubble_conns["scores"]
        assert isinstance(bubble_ids, list)
        assert isinstance(bubble_scores, dict)

        linked_ids: list[int] = []
        for cid, score in candidates:
            other = others_by_id.get(cid)
            if other is None:
                continue
            if cid not in bubble_ids:
                bubble_ids.append(cid)
            bubble_scores[str(cid)] = round(score, 4)

            # Reverse link: other -> bubble
            other_meta = _connections_meta(other)
            other_conns = other_meta["connections"]
            assert isinstance(other_conns, dict)
            other_ids = other_conns["bubble_ids"]
            other_scores = other_conns["scores"]
            assert isinstance(other_ids, list)
            assert isinstance(other_scores, dict)
            if bubble.id not in other_ids:
                other_ids.append(bubble.id)
            other_scores[str(bubble.id)] = round(score, 4)
            other.memory_metadata = other_meta

            linked_ids.append(cid)

        # Trim bubble's forward links if over cap (we may have carried older ones)
        if len(bubble_ids) > self.max_connections:
            # Keep the highest-scoring ones
            scored = sorted(
                bubble_ids,
                key=lambda i: float(bubble_scores.get(str(i), 0.0)),
                reverse=True,
            )
            keep = set(scored[: self.max_connections])
            bubble_ids[:] = [i for i in bubble_ids if i in keep]
            for k in list(bubble_scores.keys()):
                if int(k) not in keep:
                    del bubble_scores[k]

        bubble.memory_metadata = bubble_meta
        log.debug("connection_finder.linked", bubble_id=bubble.id, linked_to=linked_ids)
        return linked_ids


__all__ = ["ConnectionFinder"]
