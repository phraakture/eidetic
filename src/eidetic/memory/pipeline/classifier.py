"""Tool classifier: decide the next action for a candidate semantic fact.

Given a candidate fact and the existing memories that are similar to it (as
retrieved by the vector store), the classifier asks an LLM to pick one of
ADD / UPDATE / REPLACE / DELETE / NOOP. The LLM's JSON output is validated
into a `ToolAction` (Pydantic). The classifier is decoupled from the DB and
vector store: it just takes a `candidate_fact` string and a list of
`ExistingMemory` dataclass instances.
"""

from __future__ import annotations

from dataclasses import dataclass

from eidetic.core.llm import LLMMessage, LLMProvider
from eidetic.core.llm.base import LLMContentError, LLMError
from eidetic.memory.schemas import ToolAction
from eidetic.utils.log import Timer, get_logger
from eidetic.utils.prompts import TOOL_CALL_SYSTEM_PROMPT

log = get_logger("eidetic.pipeline.classifier")


@dataclass(frozen=True)
class ExistingMemory:
    """A memory the vector store found as similar to the candidate.

    The classifier doesn't need the full SQLAlchemy model; just the id and
    text so the LLM can reference it and so the caller can act on the
    decision.
    """

    id: int
    text: str


@dataclass(frozen=True)
class ClassificationResult:
    """The classifier's decision plus the inputs that produced it.

    `decided_action` is the literal action string the LLM chose. `text` and
    `memory_id` come straight from the validated `ToolAction`. `fallback`
    is True if the LLM failed and we defaulted to ADD (so the caller can log
    the degradation).
    """

    action: str
    memory_id: int | None
    text: str | None
    fallback: bool


class ToolClassifier:
    """Decides per-candidate-fact what action to take.

    Stateless beyond the LLM provider it's configured with — safe to share
    across conversations.
    """

    def __init__(
        self,
        llm: LLMProvider,
        *,
        temperature: float = 0.0,
    ) -> None:
        self.llm = llm
        self.temperature = temperature

    async def classify(
        self,
        candidate_fact: str,
        similar: list[ExistingMemory],
    ) -> ClassificationResult:
        """Best-effort classification.

        Returns a `ClassificationResult` with `fallback=True` if the LLM
        call or parsing failed (in which case `action` is always "ADD" and
        `text` is the candidate verbatim — better to store than miss).
        """
        log.debug("classifier.classify.start", candidate=candidate_fact[:80])
        try:
            decision = await self.classify_strict(candidate_fact, similar)
            log.debug("classifier.classify.done", action=decision.action, fallback=False)
            return ClassificationResult(
                action=decision.action,
                memory_id=decision.memory_id,
                text=decision.text,
                fallback=False,
            )
        except (LLMError, LLMContentError, ValueError) as exc:
            log.warning("classifier.classify.fallback", error=str(exc))
            return ClassificationResult(
                action="ADD",
                memory_id=None,
                text=candidate_fact,
                fallback=True,
            )

    async def classify_strict(
        self,
        candidate_fact: str,
        similar: list[ExistingMemory],
    ) -> ToolAction:
        """Strict classification: raises on LLM/parse failures.

        Raises:
            LLMError: any transient/permanent LLM provider failure.
            LLMContentError: LLM returned non-JSON or schema-invalid output.
            ValueError: candidate_fact is empty.
        """
        candidate = candidate_fact.strip()
        if not candidate:
            raise ValueError("candidate_fact must not be empty")

        messages = self._build_messages(candidate, similar)
        with Timer(
            log,
            "classifier.llm_call",
            candidate=candidate[:80],
            similar_count=len(similar),
        ):
            decision = await self.llm.complete_structured(
                messages=messages,
                output_schema=ToolAction,
                temperature=self.temperature,
            )

        # Semantic normalization: if the LLM returned an action requiring a
        # memory_id (UPDATE/REPLACE/DELETE) but omitted it, downgrade to ADD
        # so the caller can still do something safe.
        action = decision.action
        if action in ("UPDATE", "REPLACE", "DELETE") and decision.memory_id is None:
            decision = decision.model_copy(
                update={"action": "ADD", "memory_id": None, "text": decision.text or candidate}
            )
        # If the LLM provided a memory_id for ADD/NOOP, drop it — those
        # actions don't reference an existing memory.
        if action in ("ADD", "NOOP") and decision.memory_id is not None:
            decision = decision.model_copy(update={"memory_id": None})

        return decision

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------
    @staticmethod
    def _build_messages(candidate_fact: str, similar: list[ExistingMemory]) -> list[LLMMessage]:
        if similar:
            memory_context = "\n".join(f"- ID {m.id}: {m.text}" for m in similar)
        else:
            memory_context = "No existing memories found."
        user_content = (
            f"Candidate fact:\n{candidate_fact}\n\n"
            f"Existing similar memories:\n{memory_context}\n\n"
            "Decide the action."
        )
        return [
            LLMMessage(role="system", content=TOOL_CALL_SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_content),
        ]


__all__ = ["ExistingMemory", "ClassificationResult", "ToolClassifier"]
