from __future__ import annotations

from eidetic.config import EideticSettings
from eidetic.core.http import HttpTransport, HttpxTransport
from eidetic.core.llm.base import LLMProvider
from eidetic.core.llm.openai_compatible import OpenAICompatibleLLM


def build_llm_provider(
    settings: EideticSettings | None = None,
    *,
    transport: HttpTransport | None = None,
) -> LLMProvider:
    """Construct the LLM provider from settings.

    Reads `llm_provider`, `openai_api_key`, `openrouter_api_key`, `llm_model`.
    A custom transport can be injected (used by tests for mocking).
    """
    s = settings or EideticSettings()
    s.validate_required()

    if s.llm_provider == "openrouter":
        return OpenAICompatibleLLM(
            api_key=s.openrouter_api_key,
            model=s.llm_model,
            base_url="https://openrouter.ai/api/v1",
            transport=transport or HttpxTransport(),
            extra_headers={
                "HTTP-Referer": "https://github.com/phraakture/eidetic",
                "X-Title": "Eidetic",
            },
        )

    return OpenAICompatibleLLM(
        api_key=s.openai_api_key,
        model=s.llm_model,
        base_url="https://api.openai.com/v1",
        transport=transport or HttpxTransport(),
    )


__all__ = ["build_llm_provider"]
