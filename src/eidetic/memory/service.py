"""MemoryService: the high-level orchestrator for Eidetic.

This is the public surface most callers will use. It wires together the
extraction pipeline, tool classifier, embedding provider, LLM provider,
FAISS vector store, and the DB layer (via `UnitOfWork`), so callers don't
have to assemble those pieces themselves.

The service is async throughout. Each call opens its own UnitOfWork (so
each `add()` / `search()` / `update()` / `delete()` runs in its own
transaction); FAISS mutations are paired with the DB commit so a DB
rollback triggers a FAISS rollback too (we drop the in-memory store and
reload from disk on next access).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select

from eidetic.core.embedding import EmbeddingProvider
from eidetic.core.llm import LLMProvider
from eidetic.core.vector import DEFAULT_DIMS, VectorStoreManager
from eidetic.db.database import Database
from eidetic.db.models.conversation import Conversation
from eidetic.db.models.memory import Memory, MemoryType
from eidetic.db.models.message import Message, SenderEnum
from eidetic.db.repository.unit_of_work import UnitOfWork
from eidetic.memory.bubble_creator import BubbleCreator
from eidetic.memory.bubble_expirer import BubbleExpirer
from eidetic.memory.pipeline.classifier import (
    ClassificationResult,
    ExistingMemory,
    ToolClassifier,
)
from eidetic.memory.pipeline.extractor import ExtractionInput, Extractor
from eidetic.memory.schemas import (
    EpisodicBubble,
    SearchResponse,
    SearchResultHit,
    SemanticFact,
)
from eidetic.memory.summary_service import SummaryService
from eidetic.utils.log import Timer, get_logger

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

log = get_logger("eidetic.service")

DEFAULT_SEARCH_LIMIT = 10
RECENT_MESSAGES_FOR_EXTRACTION = 10
EMBEDDING_NAN_ERROR = "embedding is not usable (None/NaN)"


@dataclass(frozen=True)
class AddResult:
    """Result of a `MemoryService.add()` call."""

    conversation_id: int
    semantic_actions: list[ClassificationResult]
    bubbles: list[EpisodicBubble]


def _format_message_for_llm(msg: Message) -> str:
    """Render a DB row as `ROLE: text` for LLM context."""
    return f"{msg.sender.value.upper()}: {msg.message_text}"


def _safe_score(similarity: float, importance: float, occurred_at: datetime | None) -> float:
    """`similarity × importance × recency` — recency decays for episodic only."""
    now = datetime.now(UTC)
    if occurred_at is not None:
        tzware_occurred = occurred_at if occurred_at.tzinfo else occurred_at.replace(tzinfo=UTC)
        days_ago = max(0, (now - tzware_occurred).days)
        recency = math.exp(-0.05 * days_ago)
    else:
        recency = 1.0
    return float(similarity) * float(importance) * recency


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class MemoryService:
    """The public orchestrator. Construct once per process and share it.

    All public methods open their own `UnitOfWork` and commit before
    returning. Exceptions bubble out — the UnitOfWork rolls back the DB
    transaction, and any FAISS writes that happened mid-call are discarded
    from the in-memory cache (next call re-loads from disk).
    """

    def __init__(
        self,
        *,
        database: Database,
        embeddings: EmbeddingProvider,
        llm: LLMProvider,
        vector_store: VectorStoreManager,
        extractor: Extractor | None = None,
        classifier: ToolClassifier | None = None,
        bubble_creator: BubbleCreator | None = None,
        bubble_expirer: BubbleExpirer | None = None,
        summary_service: SummaryService | None = None,
        recent_messages_for_extraction: int = RECENT_MESSAGES_FOR_EXTRACTION,
        search_limit: int = DEFAULT_SEARCH_LIMIT,
        search_connection_expansion: int = 0,
        vector_dim: int = DEFAULT_DIMS,
    ) -> None:
        self.database = database
        self.embeddings = embeddings
        self.llm = llm
        self.vector_store = vector_store
        self.extractor = extractor or Extractor(llm)
        self.classifier = classifier or ToolClassifier(llm)
        self.bubble_creator = bubble_creator
        self.bubble_expirer = bubble_expirer
        self.summary_service = summary_service
        self.recent_messages_for_extraction = recent_messages_for_extraction
        self.default_search_limit = search_limit
        self.search_connection_expansion = search_connection_expansion
        self.vector_dim = vector_dim

    # ==================================================================
    # add()
    # ==================================================================
    async def add(
        self,
        messages: list[dict[str, str]],
        *,
        conversation_id: int,
    ) -> AddResult:
        """Add memories from a user/assistant conversation turn.

        Args:
            messages: list of `{"role": "user"|"assistant", "content": "..."}`
                      ordered chronologically. Only the last user/assistant
                      pair is extracted; earlier items are appended to the
                      DB message log too if not already there.
            conversation_id: conversation to attach to.

        Returns an `AddResult` describing what was extracted and what actions
        were taken.
        """
        log.info("memory.add.start", conversation_id=conversation_id, msg_count=len(messages))
        if len(messages) < 2:
            log.warning("memory.add.skipped", reason="less_than_2_messages")
            return AddResult(
                conversation_id=conversation_id,
                semantic_actions=[],
                bubbles=[],
            )

        async with UnitOfWork(self.database.session_factory) as uow:
            # ---- 1. Persist incoming messages ----
            with Timer(log, "memory.add.persist_messages", conversation_id=conversation_id):
                await self._persist_messages(uow, messages, conversation_id)

            # ---- 2. Build ExtractionInput from DB state ----
            with Timer(
                log,
                "memory.add.build_extraction_input",
                conversation_id=conversation_id,
            ):
                extraction_input = await self._build_extraction_input(
                    uow, messages, conversation_id
                )

            # ---- 3. Extract candidate facts + bubbles ----
            with Timer(log, "memory.add.extract", conversation_id=conversation_id):
                extraction_result = await self.extractor.extract(extraction_input)
            log.debug(
                "memory.add.extracted",
                semantic_count=len(extraction_result.semantic),
                bubble_count=len(extraction_result.bubbles),
            )

            # ---- 4. For each semantic fact: embed → search → classify → execute ----
            actions: list[ClassificationResult] = []
            for fact in extraction_result.semantic:
                result = await self._process_semantic_fact(uow, fact, conversation_id)
                actions.append(result)

            # ---- 5. Create bubbles with connections ----
            if extraction_result.bubbles and self.bubble_creator is not None:
                with Timer(log, "memory.add.create_bubbles", conversation_id=conversation_id):
                    await self.bubble_creator.create_bubbles(
                        uow, extraction_result.bubbles, conversation_id=conversation_id
                    )

            # ---- 6. Commit DB + persist FAISS ----
            await uow.commit()
            await self.vector_store.save(conversation_id)

            # ---- 7. Regenerate summary if due (its own UnitOfWork) ----
            if self.summary_service is not None:
                async with UnitOfWork(self.database.session_factory) as summary_uow:
                    await self.summary_service.maybe_summarize(summary_uow, conversation_id)
                    await summary_uow.commit()

            log.info(
                "memory.add.done",
                conversation_id=conversation_id,
                semantic_actions=len(actions),
                bubbles=len(extraction_result.bubbles),
            )
            return AddResult(
                conversation_id=conversation_id,
                semantic_actions=actions,
                bubbles=extraction_result.bubbles,
            )

    # ==================================================================
    # search()
    # ==================================================================
    async def search(
        self,
        query: str,
        *,
        conversation_id: int,
        limit: int | None = None,
    ) -> SearchResponse:
        """Search memories by semantic similarity to `query`.

        Results are scored `similarity × importance × recency` (recency only
        decays for episodic memories). Up to `limit` results are returned
        (defaults to the service's configured default).
        """
        k = limit or self.default_search_limit
        if k <= 0 or not query.strip():
            return SearchResponse(query=query, total=0, results=[])

        log.info("memory.search.start", conversation_id=conversation_id, query=query, k=k)

        # Embed query
        with Timer(log, "memory.search.embed", conversation_id=conversation_id):
            query_vec = await self.embeddings.embed_one(query)

        # FAISS search (over-fetch so we can apply scoring and trim)
        with Timer(log, "memory.search.faiss", conversation_id=conversation_id, k=k * 2):
            faiss_results = await self.vector_store.search(conversation_id, query_vec, k=k * 2)
        if not faiss_results:
            # Maybe the index is empty because it was never rebuilt from DB.
            # Rebuild and try once more.
            await self._rebuild_index_from_db(conversation_id)
            faiss_results = await self.vector_store.search(conversation_id, query_vec, k=k * 2)
        if not faiss_results:
            return SearchResponse(query=query, total=0, results=[])

        # Fetch the Memory rows
        memory_ids = [r["memory_id"] for r in faiss_results]
        faiss_scores: dict[int, float] = {r["memory_id"]: float(r["score"]) for r in faiss_results}

        async with UnitOfWork(self.database.session_factory) as uow:
            stmt = select(Memory).where(
                Memory.id.in_(memory_ids),
                Memory.is_active == True,  # noqa: E712
            )
            result = await uow.session_unsafe.execute(stmt)
            memories = list(result.scalars().all())

        if not memories:
            log.info("memory.search.done", conversation_id=conversation_id, total=0)
            return SearchResponse(query=query, total=0, results=[])

        # Score & rank
        scored: list[tuple[float, Memory]] = []
        for mem in memories:
            sim = faiss_scores.get(mem.id, 0.0)
            importance = float(mem.importance) if mem.importance is not None else 0.5
            score = _safe_score(sim, importance, mem.occurred_at if mem.is_episodic else None)
            scored.append((score, mem))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:k]

        # Build response
        hits: list[SearchResultHit] = []
        seen_ids: set[int] = set()
        for score, mem in top:
            seen_ids.add(mem.id)
            meta = mem.memory_metadata or {}
            connections_val = meta.get("connections") or {}
            if isinstance(connections_val, dict):
                bubble_ids = connections_val.get("bubble_ids") or []
            else:
                bubble_ids = []
            connections = [int(i) for i in bubble_ids] if bubble_ids else []
            hits.append(
                SearchResultHit(
                    memory_id=mem.id,
                    memory=mem.memory_text,
                    type="bubble" if mem.is_episodic else "semantic",
                    occurred_at=mem.occurred_at.isoformat() if mem.occurred_at else None,
                    score=round(score, 4),
                    connections=list(connections),
                )
            )

        # Connection expansion: include connected bubbles not already in results
        if self.search_connection_expansion > 0 and seen_ids:
            connected_ids: set[int] = set()
            for _, mem in top:
                meta = mem.memory_metadata or {}
                conns = meta.get("connections")
                if isinstance(conns, dict):
                    bids = conns.get("bubble_ids") or []
                    connected_ids.update(int(i) for i in bids if int(i) not in seen_ids)
            if connected_ids:
                connected_ids = set(list(connected_ids)[: self.search_connection_expansion])
                async with UnitOfWork(self.database.session_factory) as uow:
                    conn_memories = await uow.memories.get_by_ids(list(connected_ids))
                for cm in conn_memories:
                    if cm is not None and cm.is_active:
                        hits.append(
                            SearchResultHit(
                                memory_id=cm.id,
                                memory=cm.memory_text,
                                type="connected",
                                occurred_at=cm.occurred_at.isoformat() if cm.occurred_at else None,
                                score=0.0,
                                connections=[],
                            )
                        )
        log.info("memory.search.done", conversation_id=conversation_id, total=len(hits))
        return SearchResponse(query=query, total=len(hits), results=hits)

    # ==================================================================
    # update()
    # ==================================================================
    async def update(self, memory_id: int, *, text: str) -> Memory | None:
        """Replace the text (and embedding) of an existing memory."""
        new_text = text.strip()
        if not new_text:
            raise ValueError("text must not be empty")

        log.info("memory.update.start", memory_id=memory_id)
        async with UnitOfWork(self.database.session_factory) as uow:
            memory = await uow.memories.get(memory_id)
            if memory is None:
                log.warning("memory.update.not_found", memory_id=memory_id)
                return None
            if memory.conversation_id is None:
                return None

            embedding = await self.embeddings.embed_one(new_text)
            memory.memory_text = new_text
            memory.embedding = embedding
            memory.updated_at = datetime.now(UTC)
            await uow.session_unsafe.flush()

            await self.vector_store.update(memory.conversation_id, memory_id, embedding)
            await uow.commit()
            await self.vector_store.save(memory.conversation_id)
            log.info("memory.update.done", memory_id=memory_id)
            return memory

    # ==================================================================
    # delete()
    # ==================================================================
    async def delete(self, memory_id: int) -> dict[str, int]:
        """Soft-delete a memory (marks `is_active=False`) and removes from index."""
        log.info("memory.delete.start", memory_id=memory_id)
        async with UnitOfWork(self.database.session_factory) as uow:
            memory = await uow.memories.get(memory_id)
            if memory is None:
                raise ValueError(f"Memory with id {memory_id} not found")
            if memory.conversation_id is None:
                raise ValueError(f"Memory {memory_id} missing conversation_id")

            memory.is_active = False
            memory.updated_at = datetime.now(UTC)
            await uow.session_unsafe.flush()

            await self.vector_store.remove(memory.conversation_id, memory_id)
            await uow.commit()
            await self.vector_store.save(memory.conversation_id)
            log.info("memory.delete.done", memory_id=memory_id)
            return {"deleted_memory_id": memory_id}

    # ==================================================================
    # Internals
    # ==================================================================
    async def _persist_messages(
        self,
        uow: UnitOfWork,
        messages: list[dict[str, str]],
        conversation_id: int,
    ) -> None:
        """Append every message to the DB message log."""
        rows: list[Message] = []
        for m in messages:
            role = m.get("role", "").lower()
            content = (m.get("content") or "").strip()
            if not content:
                continue
            try:
                sender = SenderEnum(role)
            except ValueError:
                continue
            rows.append(
                Message(
                    conversation_id=conversation_id,
                    sender=sender,
                    message_text=content,
                )
            )
        if rows:
            uow.session_unsafe.add_all(rows)
            await uow.session_unsafe.flush()

    async def _build_extraction_input(
        self,
        uow: UnitOfWork,
        messages: list[dict[str, str]],
        conversation_id: int,
    ) -> ExtractionInput:
        """Pull summary + recent messages from DB and grab the latest pair."""
        # Latest user/assistant pair from the incoming `messages` (not the DB;
        # the messages are already persisted by step 1 of `add()` but we want
        # the *just-passed-in* content for extraction, not whatever the DB
        # flushed.)
        user_msg = messages[-2]
        assistant_msg = messages[-1]
        latest_interaction = (
            f"{user_msg['role'].upper()}: {user_msg['content']}\n"
            f"{assistant_msg['role'].upper()}: {assistant_msg['content']}"
        )

        # Summary
        summary = await uow.summaries.get_for_conversation(conversation_id)
        summary_text = summary.summary_text if summary else ""

        # Recent messages (most-recent N before this turn, chronological order)
        recent = await uow.messages.recent_for_conversation(
            conversation_id,
            limit=self.recent_messages_for_extraction,
        )
        # `recent_for_conversation` returns chronological order excluding the
        # current pair (since we flushed them; the DB returns them at the end).
        # Drop the last two (just-persisted) so we don't duplicate ourselves
        # in the context window.
        if len(recent) >= 2:
            recent = recent[:-2]
        recent_text = "\n".join(_format_message_for_llm(m) for m in recent)

        return ExtractionInput(
            latest_interaction=latest_interaction,
            summary_text=summary_text,
            recent_messages=recent_text,
        )

    async def _process_semantic_fact(
        self,
        uow: UnitOfWork,
        fact: SemanticFact,
        conversation_id: int,
    ) -> ClassificationResult:
        """Embed fact → FAISS search → classify → execute the chosen action."""
        candidate = fact.text
        log.debug("memory.process_fact.embed", text=candidate[:80])
        embedding = await self.embeddings.embed_one(candidate)

        log.debug("memory.process_fact.search", conversation_id=conversation_id)
        similar_raw = await self.vector_store.search(conversation_id, embedding, k=10)
        similar_ids = [r["memory_id"] for r in similar_raw]
        similar_memories = await uow.memories.get_by_ids(similar_ids)
        similar = [
            ExistingMemory(id=m.id, text=m.memory_text) for m in similar_memories if m.is_active
        ]

        result = await self.classifier.classify(candidate, similar)
        log.debug(
            "memory.process_fact.classified",
            action=result.action,
            memory_id=result.memory_id,
        )

        await self._execute_action(uow, result, conversation_id, embedding)
        return result

    async def _execute_action(
        self,
        uow: UnitOfWork,
        result: ClassificationResult,
        conversation_id: int,
        embedding: list[float],
    ) -> None:
        action = result.action
        log.debug("memory.execute_action", action=action, memory_id=result.memory_id)
        if action == "ADD":
            text = (result.text or "").strip()
            if not text:
                return
            memory = await uow.memories.create(
                conversation_id=conversation_id,
                memory_text=text,
                embedding=embedding,
                memory_type=MemoryType.SEMANTIC,
            )
            await self.vector_store.add(conversation_id, memory.id, embedding)
            return

        if action == "UPDATE" and result.memory_id is not None:
            text = (result.text or "").strip()
            if not text:
                return
            updated = await uow.memories.update_text(
                result.memory_id,
                new_text=text,
                new_embedding=embedding,
            )
            if updated is None:
                return
            await self.vector_store.update(updated.conversation_id, updated.id, embedding)
            return

        if action == "REPLACE" and result.memory_id is not None:
            old = await uow.memories.get(result.memory_id)
            text = (result.text or "").strip()
            if old is not None:
                await uow.memories.delete(old)
                await self.vector_store.remove(old.conversation_id, old.id)
            if text:
                new_memory = await uow.memories.create(
                    conversation_id=conversation_id,
                    memory_text=text,
                    embedding=embedding,
                    memory_type=MemoryType.SEMANTIC,
                )
                await self.vector_store.add(conversation_id, new_memory.id, embedding)
            return

        if action == "DELETE" and result.memory_id is not None:
            old = await uow.memories.get(result.memory_id)
            if old is None:
                return
            await uow.memories.delete(old)
            await self.vector_store.remove(old.conversation_id, old.id)
            return

        # NOOP or unknown: do nothing
        return

    # ==================================================================
    # expire_bubbles()
    # ==================================================================
    async def expire_bubbles(self, conversation_id: int | None = None) -> dict[str, int]:
        """Run bubble TTL expiry. Delegates to `BubbleExpirer`."""
        if self.bubble_expirer is None:
            return {"conversation_id": conversation_id or 0, "expired_count": 0}
        return await self.bubble_expirer.expire(conversation_id)

    # ==================================================================
    # _rebuild_index_from_db
    # ==================================================================
    async def _rebuild_index_from_db(self, conversation_id: int) -> None:
        """Load all active memories with embeddings and rebuild the FAISS index."""
        log.info("memory.rebuild_index.start", conversation_id=conversation_id)
        async with UnitOfWork(self.database.session_factory) as uow:
            stmt = select(Memory).where(
                Memory.conversation_id == conversation_id,
                Memory.is_active == True,  # noqa: E712
                Memory.embedding.is_not(None),
            )
            result = await uow.session_unsafe.execute(stmt)
            memories = list(result.scalars().all())
        items: list[tuple[int, list[float]]] = []
        for mem in memories:
            if mem.embedding is not None:
                items.append((mem.id, list(mem.embedding)))
        await self.vector_store.rebuild(conversation_id, items)
        log.info("memory.rebuild_index.done", conversation_id=conversation_id, count=len(items))

    # ==================================================================
    # Helpers for callers / tests
    # ==================================================================
    async def get_all_memories(self, conversation_id: int) -> list[Memory]:
        """Return all active memories for `conversation_id`. For tests/CLI."""
        async with UnitOfWork(self.database.session_factory) as uow:
            return await uow.memories.list_actives_for_conversation(conversation_id, limit=10_000)

    async def create_conversation(self) -> Conversation:
        async with UnitOfWork(self.database.session_factory) as uow:
            conv = await uow.conversations.create()
            await uow.commit()
            return conv


__all__ = ["MemoryService", "AddResult"]
