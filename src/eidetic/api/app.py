"""FastAPI application exposing Eidetic memory operations over HTTP.

Run with::

    eidetic serve
    # or
    uvicorn eidetic.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from eidetic.config import EideticSettings
from eidetic.memory.factory import build_memory_service
from eidetic.memory.service import MemoryService
from eidetic.utils.log import configure_logging, get_logger

log = get_logger("eidetic.api")

# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------

_service: MemoryService | None = None


def get_service() -> MemoryService:
    if _service is None:
        raise RuntimeError("MemoryService not initialised (lifespan not run)")
    return _service


# ------------------------------------------------------------------
# Request / response schemas
# ------------------------------------------------------------------

class ConversationCreateResponse(BaseModel):
    conversation_id: int


class AddMemoriesRequest(BaseModel):
    messages: list[dict[str, str]] = Field(
        ...,
        examples=[[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]],
    )
    conversation_id: int


class AddMemoriesResponse(BaseModel):
    conversation_id: int
    semantic_actions: list[dict[str, Any]] = Field(default_factory=list)
    bubbles: list[dict[str, Any]] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    conversation_id: int
    limit: int | None = None


class UpdateMemoryRequest(BaseModel):
    text: str = Field(..., min_length=1)


class DeleteMemoryResponse(BaseModel):
    deleted_memory_id: int


class ExpireBubblesResponse(BaseModel):
    conversation_id: int
    expired_count: int


class HealthResponse(BaseModel):
    status: str = "ok"


# ------------------------------------------------------------------
# Lifespan
# ------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI) -> Any:
    global _service
    settings = EideticSettings()
    configure_logging(debug=settings.debug)
    _service = build_memory_service(settings)
    log.info("api.startup", debug=settings.debug)
    yield
    log.info("api.shutdown")


# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------

app = FastAPI(
    title="Eidetic Memory API",
    version="0.1.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------
# Health
# ------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


# ------------------------------------------------------------------
# Conversations
# ------------------------------------------------------------------

@app.post("/conversations", response_model=ConversationCreateResponse)
async def create_conversation() -> ConversationCreateResponse:
    svc = get_service()
    conv = await svc.create_conversation()
    log.info("api.conversation.created", conversation_id=conv.id)
    return ConversationCreateResponse(conversation_id=conv.id)


# ------------------------------------------------------------------
# Memories
# ------------------------------------------------------------------

@app.post("/memories", response_model=AddMemoriesResponse)
async def add_memories(body: AddMemoriesRequest) -> AddMemoriesResponse:
    svc = get_service()
    result = await svc.add(body.messages, conversation_id=body.conversation_id)
    return AddMemoriesResponse(
        conversation_id=result.conversation_id,
        semantic_actions=[
            {"action": a.action, "memory_id": a.memory_id, "text": a.text, "fallback": a.fallback}
            for a in result.semantic_actions
        ],
        bubbles=[{"text": b.text, "importance": b.importance} for b in result.bubbles],
    )


@app.get("/memories/search", response_model=dict[str, Any])
async def search_memories(
    query: str, conversation_id: int, limit: int | None = None
) -> dict[str, Any]:
    svc = get_service()
    result = await svc.search(query, conversation_id=conversation_id, limit=limit)
    return result.model_dump()


@app.put("/memories/{memory_id}", response_model=dict[str, Any])
async def update_memory(memory_id: int, body: UpdateMemoryRequest) -> dict[str, Any]:
    svc = get_service()
    memory = await svc.update(memory_id, text=body.text)
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {
        "id": memory.id,
        "memory_text": memory.memory_text,
        "memory_type": memory.memory_type.value if memory.memory_type else None,
        "is_active": memory.is_active,
    }


@app.delete("/memories/{memory_id}", response_model=DeleteMemoryResponse)
async def delete_memory(memory_id: int) -> DeleteMemoryResponse:
    svc = get_service()
    try:
        result = await svc.delete(memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return DeleteMemoryResponse(**result)


# ------------------------------------------------------------------
# Bubbles
# ------------------------------------------------------------------

@app.post("/bubbles/expire", response_model=ExpireBubblesResponse)
async def expire_bubbles(conversation_id: int | None = None) -> ExpireBubblesResponse:
    svc = get_service()
    result = await svc.expire_bubbles(conversation_id)
    return ExpireBubblesResponse(**result)


__all__ = ["app"]
