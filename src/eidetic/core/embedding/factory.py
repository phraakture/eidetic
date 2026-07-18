from __future__ import annotations

from eidetic.config import EideticSettings
from eidetic.core.embedding.base import EmbeddingProvider
from eidetic.core.embedding.openai_compatible import (
    DEFAULT_DIMS,
    OpenAICompatibleEmbeddings,
)
from eidetic.core.http import HttpTransport, HttpxTransport


def build_embedding_provider(
    settings: EideticSettings | None = None,
    *,
    transport: HttpTransport | None = None,
) -> EmbeddingProvider:
    """Construct the embedding provider from settings.

    Reads `llm_provider`, `openai_api_key`, `openrouter_api_key`, `embedding_model`.
    A custom transport can be injected (used by tests for mocking).
    """
    s = settings or EideticSettings()
    s.validate_required()

    if s.llm_provider == "openrouter":
        return OpenAICompatibleEmbeddings(
            api_key=s.openrouter_api_key,
            model=s.embedding_model,
            base_url="https://openrouter.ai/api/v1",
            dims=DEFAULT_DIMS,
            transport=transport or HttpxTransport(),
            extra_headers={
                "HTTP-Referer": "https://github.com/phraakture/eidetic",
                "X-Title": "Eidetic",
            },
        )

    return OpenAICompatibleEmbeddings(
        api_key=s.openai_api_key,
        model=s.embedding_model,
        base_url="https://api.openai.com/v1",
        dims=DEFAULT_DIMS,
        transport=transport or HttpxTransport(),
    )


__all__ = ["build_embedding_provider"]
