"""Extraction pipeline: turn a conversation turn into structured memories.

The extractor takes the latest user/assistant pair plus lightweight context
(the running conversation summary and the most recent N messages) and asks an
LLM to produce a structured `ExtractionResult`. It only ever extracts from
the latest interaction — the summary and recent messages are passed for
context only, as enforced by `EXTRACTION_SYSTEM_PROMPT`.
"""

from __future__ import annotations

from dataclasses import dataclass

from eidetic.core.llm import LLMMessage, LLMProvider
from eidetic.core.llm.base import LLMContentError, LLMError
from eidetic.memory.schemas import ExtractionResult
from eidetic.utils.log import Timer, get_logger
from eidetic.utils.prompts import EXTRACTION_SYSTEM_PROMPT

log = get_logger("eidetic.pipeline.extractor")


@dataclass(frozen=True)
class ExtractionInput:
    """Inputs to one extraction call.

    All three fields are strings already formatted by the caller
    (e.g. `"USER: hi"` lines). Keeping them pre-formatted means this module
    doesn't need to know about the DB schema.
    """

    latest_interaction: str
    summary_text: str
    recent_messages: str


class Extractor:
    """Extracts structured memories from a conversation turn.

    Stateless beyond its configured LLM provider — safe to share across
    conversations. Caller is responsible for what counts as "latest
    interaction" and "recent messages"; this class just formats the prompt
    and validates the LLM's JSON output into `ExtractionResult`.
    """

    def __init__(
        self,
        llm: LLMProvider,
        *,
        temperature: float = 0.1,
    ) -> None:
        self.llm = llm
        self.temperature = temperature

    async def extract(self, inp: ExtractionInput) -> ExtractionResult:
        """Run extraction and return a validated `ExtractionResult`.

        Returns an empty `ExtractionResult` (no facts, no bubbles) if the LLM
        call fails for any reason — extraction is best-effort and should not
        crash the caller. If you need to distinguish "model said nothing"
        from "model errored", catch `LLMError` / `LLMContentError` yourself
        and call `.extract_strict()` instead.
        """
        log.debug("extractor.extract.start")
        try:
            result = await self.extract_strict(inp)
            log.debug(
                "extractor.extract.done",
                semantic=len(result.semantic),
                bubbles=len(result.bubbles),
            )
            return result
        except (LLMError, LLMContentError) as exc:
            log.warning("extractor.extract.failed", error=str(exc))
            return ExtractionResult(semantic=[], bubbles=[])

    async def extract_strict(self, inp: ExtractionInput) -> ExtractionResult:
        """Like `extract()` but raises on LLM/parse failures.

        Raises:
            LLMError: any transient/permanent LLM provider failure.
            LLMContentError: LLM returned non-JSON or schema-invalid output.
        """
        messages = self._build_messages(inp)
        with Timer(log, "extractor.llm_call"):
            return await self.llm.complete_structured(
                messages=messages,
                output_schema=ExtractionResult,
                temperature=self.temperature,
            )

    # ------------------------------------------------------------------
    # Prompt assembly
    # ------------------------------------------------------------------
    @staticmethod
    def _build_messages(inp: ExtractionInput) -> list[LLMMessage]:
        user_content = (
            "Conversation Summary:\n"
            f"{inp.summary_text or '(no summary yet)'}\n\n"
            "Recent Messages:\n"
            f"{inp.recent_messages or '(no recent messages)'}\n\n"
            "Latest Interaction:\n"
            f"{inp.latest_interaction or '(empty)'}\n\n"
            "Extract memory facts (semantic facts and bubbles) from the "
            "Latest Interaction only, following the system rules."
        )
        return [
            LLMMessage(role="system", content=EXTRACTION_SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_content),
        ]


__all__ = ["ExtractionInput", "Extractor"]
