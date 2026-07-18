from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class EmbeddingRequest(BaseModel):
    """A request to embed a batch of texts."""

    texts: list[str] = Field(..., min_length=1)
    model: str = "text-embedding-3-small"

    def __len__(self) -> int:
        return len(self.texts)


class EmbeddingResponse(BaseModel):
    """An embedding response — vectors in the same order as the request."""

    model: str
    vectors: list[list[float]]
    dims: int

    def __len__(self) -> int:
        return len(self.vectors)


class EmbeddingError(Exception):
    """Base error for any embedding provider failure."""

    def __init__(self, message: str, *, cause: Exception | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class EmbeddingTimeoutError(EmbeddingError):
    """The embedding provider did not respond in time."""


class EmbeddingAuthorizationError(EmbeddingError):
    """The embedding provider rejected the API key."""


class EmbeddingRateLimitError(EmbeddingError):
    """The embedding provider rate-limited the request."""


class EmbeddingProviderUnavailableError(EmbeddingError):
    """The embedding provider returned a 5xx / connection failure."""


class EmbeddingProvider(ABC):
    """Abstract async embedding provider.

    Concrete implementations embed text via a remote HTTP API (OpenAI,
    OpenRouter, ...). All methods are async and coroutine-safe.
    """

    model: str
    dims: int

    @abstractmethod
    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        """Embed a batch of texts. Raises `EmbeddingError` on failure."""

    async def embed_one(self, text: str) -> list[float]:
        """Convenience: embed a single string, returning its vector."""
        resp = await self.embed(EmbeddingRequest(texts=[text], model=self.model))
        return resp.vectors[0]

    async def aclose(self) -> None:
        """Release any underlying resources (HTTP client, etc.)."""
        # default no-op for stateless providers
        return None


__all__ = [
    "EmbeddingProvider",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "EmbeddingError",
    "EmbeddingTimeoutError",
    "EmbeddingAuthorizationError",
    "EmbeddingRateLimitError",
    "EmbeddingProviderUnavailableError",
]
