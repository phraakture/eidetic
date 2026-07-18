from eidetic.core.embedding.base import (
    EmbeddingAuthorizationError,
    EmbeddingError,
    EmbeddingProvider,
    EmbeddingProviderUnavailableError,
    EmbeddingRateLimitError,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingTimeoutError,
)
from eidetic.core.embedding.factory import build_embedding_provider
from eidetic.core.embedding.openai_compatible import OpenAICompatibleEmbeddings

__all__ = [
    "EmbeddingProvider",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "EmbeddingError",
    "EmbeddingTimeoutError",
    "EmbeddingAuthorizationError",
    "EmbeddingRateLimitError",
    "EmbeddingProviderUnavailableError",
    "OpenAICompatibleEmbeddings",
    "build_embedding_provider",
]
