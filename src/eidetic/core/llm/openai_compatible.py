from __future__ import annotations

import asyncio
import random
from typing import Any

import httpx

from eidetic.core.http import HttpTransport, HttpxTransport
from eidetic.core.llm.base import (
    LLMAuthorizationError,
    LLMContentError,
    LLMError,
    LLMProvider,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
)

DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 3


class OpenAICompatibleLLM(LLMProvider):
    """Async LLM client for any OpenAI-compatible `/v1/chat/completions` API.

    Covers `api.openai.com` directly and `openrouter.ai/api/v1` via `base_url`.
    Includes bounded retries with exponential backoff, explicit error typing,
    and graceful transport injection for tests.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: HttpTransport | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required for OpenAICompatibleLLM")
        self.model = model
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

    async def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload = self._payload(request)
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
                return self._parse(resp.json(), expected_model=request.model)
            except (
                LLMTimeoutError,
                LLMProviderUnavailableError,
                LLMRateLimitError,
                httpx.TransportError,
                httpx.RequestError,
            ) as e:
                last_exc = e
                if attempt < self.max_retries:
                    backoff = self._backoff_seconds(attempt)
                    await asyncio.sleep(backoff)
                    continue
                raise self._classify_known(last_exc) from last_exc
            except LLMAuthorizationError:
                raise
            except LLMContentError:
                # Malformed completion — retrying may help if the model was
                # flaky, but it's a soft error. Don't retry on empty bodies
                # because the model will likely return empty again.
                raise
            except Exception as e:
                last_exc = e
                raise LLMError(f"Unhandled LLM error: {e}", cause=e) from e

        raise LLMError("Exhausted retries without response", cause=last_exc)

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

    def _payload(self, request: LLMRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.response_format is not None:
            payload["response_format"] = request.response_format
        return payload

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        try:
            body: Any = resp.json()
            msg = body.get("error", {}).get("message") or str(body)
        except Exception:
            msg = resp.text or f"<empty body, status={resp.status_code}>"

        if resp.status_code in (401, 403):
            raise LLMAuthorizationError(msg)
        if resp.status_code == 429:
            raise LLMRateLimitError(msg)
        if resp.status_code >= 500:
            raise LLMProviderUnavailableError(msg, cause=Exception(msg))
        raise LLMError(f"HTTP {resp.status_code}: {msg}")

    def _parse(self, body: dict[str, Any], *, expected_model: str) -> LLMResponse:
        try:
            choices = body["choices"]
            first = choices[0]
            content = first["message"]["content"]
            finish_reason = first.get("finish_reason")
        except (KeyError, IndexError, TypeError) as e:
            raise LLMContentError(
                "Malformed LLM response: missing choices/message/content",
                cause=e,
            ) from e

        if content is None:
            raise LLMContentError("LLM returned None content")

        text = str(content).strip()
        if not text:
            raise LLMContentError("LLM returned empty content")

        model = body.get("model", expected_model)
        return LLMResponse(model=model, content=text, finish_reason=finish_reason, raw=body)

    @staticmethod
    def _classify_known(exc: Exception | None) -> LLMError:
        if exc is None:
            return LLMError("Unknown error")
        if isinstance(exc, httpx.TimeoutException):
            return LLMTimeoutError(str(exc), cause=exc)
        if isinstance(exc, httpx.ConnectError):
            return LLMProviderUnavailableError(str(exc), cause=exc)
        if isinstance(exc, LLMError):
            return exc
        return LLMError(f"Unhandled error: {exc}", cause=exc)


__all__ = ["OpenAICompatibleLLM", "DEFAULT_TIMEOUT", "DEFAULT_MAX_RETRIES"]
