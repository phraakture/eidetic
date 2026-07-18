from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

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
from eidetic.core.http import HttpTransport, HttpxTransport

RetryFactory = Callable[
    [Callable[[], Awaitable[EmbeddingResponse]], int],
    Callable[[], Awaitable[EmbeddingResponse]],
]


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_DIMS = 1536
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 3


class OpenAICompatibleEmbeddings(EmbeddingProvider):
    """Async embedding client for any OpenAI-compatible HTTP API.

    Covers `api.openai.com` directly and `openrouter.ai/api/v1` via `base_url`.
    Includes bounded retries with exponential backoff, explicit error typing,
    and graceful transport injection for tests.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = DEFAULT_BASE_URL,
        dims: int = DEFAULT_DIMS,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: HttpTransport | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required for OpenAICompatibleEmbeddings")
        self.model = model
        self.dims = dims
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.transport: HttpTransport = transport or HttpxTransport()
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "eidetic",
        }
        if extra_headers:
            self._headers.update(extra_headers)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------
    async def embed(self, request: EmbeddingRequest) -> EmbeddingResponse:
        url = f"{self.base_url}/embeddings"
        payload = {"model": request.model, "input": request.texts}
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = await self.transport.post(
                    url,
                    json=payload,
                    headers=self._headers,
                    timeout=self.timeout,
                )
                self._raise_for_status(resp)
                return self._parse(resp.json())
            except (
                EmbeddingTimeoutError,
                EmbeddingProviderUnavailableError,
                EmbeddingRateLimitError,
                httpx.TransportError,
                httpx.RequestError,
            ) as e:
                last_exc = e
                if attempt < self.max_retries:
                    backoff = self._backoff_seconds(attempt)
                    await asyncio.sleep(backoff)
                    continue
                raise self._classify_known(last_exc) from last_exc
            except EmbeddingAuthorizationError:
                raise
            except Exception as e:
                last_exc = e
                raise EmbeddingError(f"Unhandled embedding error: {e}", cause=e) from e

        raise EmbeddingError("Exhausted retries without response", cause=last_exc)

    async def aclose(self) -> None:
        await self.transport.aclose()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        """Exponential backoff with jitter: 0.5, 1, 2, ... + 0-100ms jitter."""
        base: float = 0.5 * (2**attempt)
        jitter: float = random.uniform(0.0, 0.1)
        return base + jitter

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        try:
            body: Any = resp.json()
            msg = body.get("error", {}).get("message") or str(body)
        except Exception:
            msg = resp.text or f"<empty body, status={resp.status_code}>"

        if resp.status_code in (401, 403):
            raise EmbeddingAuthorizationError(msg)
        if resp.status_code == 429:
            raise EmbeddingRateLimitError(msg)
        if resp.status_code >= 500:
            raise EmbeddingProviderUnavailableError(msg, cause=Exception(msg))
        raise EmbeddingError(f"HTTP {resp.status_code}: {msg}")

    def _parse(self, body: dict[str, Any]) -> EmbeddingResponse:
        data: list[dict[str, Any]] = body.get("data", [])
        try:
            vectors = [
                entry["embedding"] for entry in sorted(data, key=lambda d: d.get("index", 0))
            ]
        except (KeyError, TypeError) as e:
            raise EmbeddingError("Malformed embedding response: missing 'embedding' field") from e
        model = body.get("model", self.model)
        dims = len(vectors[0]) if vectors else 0
        return EmbeddingResponse(model=model, vectors=vectors, dims=dims)

    @staticmethod
    def _classify_known(exc: Exception | None) -> EmbeddingError:
        if exc is None:
            return EmbeddingError("Unknown error")
        if isinstance(exc, httpx.TimeoutException):
            return EmbeddingTimeoutError(str(exc), cause=exc)
        if isinstance(exc, httpx.ConnectError):
            return EmbeddingProviderUnavailableError(str(exc), cause=exc)
        if isinstance(exc, EmbeddingError):
            return exc
        return EmbeddingError(f"Unhandled error: {exc}", cause=exc)


__all__ = ["OpenAICompatibleEmbeddings", "DEFAULT_BASE_URL", "DEFAULT_DIMS"]
