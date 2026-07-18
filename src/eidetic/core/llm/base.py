from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    """A single chat message in OpenAI-compatible format."""

    role: str  # "system" | "user" | "assistant"
    content: str


class LLMRequest(BaseModel):
    """A request to an LLM chat completion endpoint."""

    messages: list[LLMMessage] = Field(..., min_length=1)
    model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int | None = None
    response_format: dict[str, Any] | None = None  # OpenAI-style {"type": "json_object"}

    def __len__(self) -> int:
        return len(self.messages)


class LLMResponse(BaseModel):
    """An LLM completion response — just the text + metadata we care about."""

    model: str
    content: str
    finish_reason: str | None = None
    raw: dict[str, Any] | None = None  # full provider response, for debugging


class LLMError(Exception):
    """Base error for any LLM provider failure."""

    def __init__(self, message: str, *, cause: Exception | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class LLMTimeoutError(LLMError):
    """The LLM provider did not respond in time."""


class LLMAuthorizationError(LLMError):
    """The LLM provider rejected the API key."""


class LLMRateLimitError(LLMError):
    """The LLM provider rate-limited the request."""


class LLMProviderUnavailableError(LLMError):
    """The LLM provider returned a 5xx / connection failure."""


class LLMContentError(LLMError):
    """The LLM returned an empty or otherwise unusable completion."""


StructuredT = TypeVar("StructuredT", bound=BaseModel)


class LLMProvider(ABC):
    """Abstract async LLM provider.

    Concrete implementations talk to OpenAI / OpenRouter / etc. over HTTP.
    All methods are async and coroutine-safe.
    """

    model: str

    @abstractmethod
    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Generate a single chat completion."""

    async def complete_text(self, messages: list[LLMMessage], **kwargs: Any) -> str:
        """Convenience: return just the assistant content."""
        request = LLMRequest(messages=messages, model=self.model, **kwargs)
        resp = await self.complete(request)
        return resp.content

    async def complete_structured(
        self,
        messages: list[LLMMessage],
        output_schema: type[StructuredT],
        **kwargs: Any,
    ) -> StructuredT:
        """Call LLM and parse the response into a Pydantic model.

        Adjusts the prompt to request JSON, validates the output, and raises
        `LLMContentError` if the model output cannot be parsed.
        """
        request = LLMRequest(
            messages=messages,
            model=self.model,
            response_format={"type": "json_object"},
            **kwargs,
        )
        resp = await self.complete(request)
        try:
            import json

            data = json.loads(resp.content)
        except json.JSONDecodeError as e:
            raise LLMContentError(
                f"LLM did not return valid JSON: {e}",
                cause=e,
            ) from e
        return output_schema.model_validate(data)

    async def aclose(self) -> None:
        """Release any underlying resources."""
        return None


__all__ = [
    "LLMProvider",
    "LLMMessage",
    "LLMRequest",
    "LLMResponse",
    "LLMError",
    "LLMTimeoutError",
    "LLMAuthorizationError",
    "LLMRateLimitError",
    "LLMProviderUnavailableError",
    "LLMContentError",
]
