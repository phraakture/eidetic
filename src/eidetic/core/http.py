from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx


class HttpTransport(ABC):
    """Abstract async HTTP transport so providers can be tested with a mock."""

    @abstractmethod
    async def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> httpx.Response: ...

    @abstractmethod
    async def aclose(self) -> None: ...


class HttpxTransport(HttpTransport):
    """Default transport backed by a single shared `httpx.AsyncClient`."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0))
        self._owns_client = client is None

    async def post(
        self,
        url: str,
        *,
        json: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> httpx.Response:
        return await self._client.post(
            url,
            json=json,
            headers=headers,
            timeout=timeout,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


__all__ = ["HttpTransport", "HttpxTransport"]
