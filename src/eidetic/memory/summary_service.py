"""SummaryService: incremental conversation summarization.

The summary is regenerated whenever the message count has grown by at least
`threshold` since the last summary. The summary is stored in a single
`ConversationSummary` row per conversation (upserted each time).

The summary text is fed back into every extraction call as context, giving the
extractor awareness of what was already discussed without needing the full
message history.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from eidetic.core.llm import LLMProvider
from eidetic.core.llm.base import LLMMessage
from eidetic.utils.log import Timer, get_logger
from eidetic.utils.prompts import SUMMARY_SYSTEM_PROMPT

log = get_logger("eidetic.summary_service")

if TYPE_CHECKING:
    from eidetic.db.database import Database
    from eidetic.db.repository.unit_of_work import UnitOfWork


DEFAULT_SUMMARY_THRESHOLD = 20
MAX_MESSAGES_FOR_SUMMARY = 200


class SummaryService:
    """Regenerate conversation summaries when enough new messages arrive."""

    def __init__(
        self,
        llm: LLMProvider,
        database: Database,
        *,
        threshold: int = DEFAULT_SUMMARY_THRESHOLD,
        temperature: float = 0.2,
    ) -> None:
        self.llm = llm
        self.database = database
        self.threshold = threshold
        self.temperature = temperature

    # ==================================================================
    # maybe_summarize
    # ==================================================================
    async def maybe_summarize(self, uow: UnitOfWork, conversation_id: int) -> bool:
        """Check whether the conversation needs a fresh summary and generate one.

        Args:
            uow: active UnitOfWork (caller owns commit).
            conversation_id: which conversation.

        Returns:
            True if a new summary was generated, False if not yet due.
        """
        total = await uow.messages.count_for_conversation(conversation_id)
        existing = await uow.summaries.get_for_conversation(conversation_id)
        last_count = existing.message_count_at_summary if existing else 0

        if total - last_count < self.threshold:
            log.debug(
                "summary_service.skipped",
                conversation_id=conversation_id,
                total=total,
                last_count=last_count,
            )
            return False

        log.info(
            "summary_service.generating",
            conversation_id=conversation_id,
            total_messages=total,
        )
        with Timer(log, "summary_service.llm_call", conversation_id=conversation_id):
            summary_text = await self._generate_summary(uow, conversation_id)
        await uow.summaries.upsert(
            conversation_id=conversation_id,
            summary_text=summary_text,
            message_count_at_summary=total,
        )
        log.info("summary_service.done", conversation_id=conversation_id, length=len(summary_text))
        return True

    # ==================================================================
    # get_summary
    # ==================================================================
    async def get_summary(self, conversation_id: int) -> str:
        """Return the current summary text, or empty string if none."""
        from eidetic.db.repository.unit_of_work import UnitOfWork

        async with UnitOfWork(self.database.session_factory) as uow:
            existing = await uow.summaries.get_for_conversation(conversation_id)
            return existing.summary_text if existing else ""

    # ==================================================================
    # _generate_summary
    # ==================================================================
    async def _generate_summary(self, uow: UnitOfWork, conversation_id: int) -> str:
        """Fetch all messages, call the LLM, return the summary text."""
        messages = await uow.messages.list_for_conversation(
            conversation_id, limit=MAX_MESSAGES_FOR_SUMMARY, ascending=True
        )
        transcript = "\n".join(f"{m.sender.value.upper()}: {m.message_text}" for m in messages)

        user_content = (
            f"Summarize the following conversation:\n\n{transcript or '(empty conversation)'}"
        )
        text = await self.llm.complete_text(
            messages=[
                LLMMessage(role="system", content=SUMMARY_SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_content),
            ],
            temperature=self.temperature,
        )
        return text.strip() if text.strip() else "(summary unavailable)"


__all__ = ["SummaryService"]
