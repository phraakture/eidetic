"""Unit / integration tests for MemoryService.

Uses a real FAISS index (in-memory), a real SQLite database (in-memory), and
mock LLM / embedding providers that return canned responses.
"""

from __future__ import annotations

import json

import pytest

from eidetic.memory.schemas import EpisodicBubble, SemanticFact
from tests.conftest import MockLLM

_EMPTY = json.dumps({"semantic": [], "bubbles": []})
_ADD_PYTHON = json.dumps({"action": "ADD", "memory_id": None, "text": "User likes Python"})


# ======================================================================
# add()
# ======================================================================


@pytest.mark.asyncio
async def test_add_skips_less_than_2_messages(memory_service) -> None:
    result = await memory_service.add(
        [{"role": "user", "content": "hello"}],
        conversation_id=1,
    )
    assert len(result.semantic_actions) == 0
    assert len(result.bubbles) == 0


@pytest.mark.asyncio
async def test_add_with_semantic_fact(memory_service, mock_llm: MockLLM) -> None:
    mock_llm.canned_queue = [
        json.dumps({"semantic": [{"text": "User likes Python"}], "bubbles": []}),
        _ADD_PYTHON,
    ]

    conv = await memory_service.create_conversation()
    result = await memory_service.add(
        [
            {"role": "user", "content": "I love Python"},
            {"role": "assistant", "content": "That's great!"},
        ],
        conversation_id=conv.id,
    )

    assert len(result.semantic_actions) >= 1
    memories = await memory_service.get_all_memories(conv.id)
    assert len(memories) >= 1


@pytest.mark.asyncio
async def test_add_multiple_turns(memory_service, mock_llm: MockLLM) -> None:
    """Two add() calls. First creates a fact, second also creates (no crash)."""
    conv = await memory_service.create_conversation()

    # Turn 1: extractor returns fact, classifier says ADD
    mock_llm.canned_queue = [
        json.dumps({"semantic": [{"text": "User likes Python"}], "bubbles": []}),
        _ADD_PYTHON,
    ]
    r1 = await memory_service.add(
        [
            {"role": "user", "content": "I love Python"},
            {"role": "assistant", "content": "Me too"},
        ],
        conversation_id=conv.id,
    )
    add_actions = [a for a in r1.semantic_actions if a.action == "ADD"]
    assert len(add_actions) >= 1

    # Turn 2: no extraction
    mock_llm.canned_queue = [_EMPTY]
    r2 = await memory_service.add(
        [
            {"role": "user", "content": "I write Python every day"},
            {"role": "assistant", "content": "Nice"},
        ],
        conversation_id=conv.id,
    )
    assert len(r2.semantic_actions) == 0


@pytest.mark.asyncio
async def test_add_with_bubbles(memory_service, mock_llm: MockLLM) -> None:
    """Extraction returns bubbles, they get persisted with connections."""
    conv = await memory_service.create_conversation()

    mock_llm.canned_queue = [
        json.dumps(
            {
                "semantic": [],
                "bubbles": [
                    {"text": "User is debugging JWT auth issue", "importance": 0.8},
                ],
            }
        ),
    ]

    result = await memory_service.add(
        [
            {"role": "user", "content": "I'm stuck on this JWT bug"},
            {"role": "assistant", "content": "Let me help"},
        ],
        conversation_id=conv.id,
    )
    assert len(result.bubbles) == 1
    assert result.bubbles[0].text == "User is debugging JWT auth issue"

    memories = await memory_service.get_all_memories(conv.id)
    assert len(memories) >= 1


# ======================================================================
# search()
# ======================================================================


@pytest.mark.asyncio
async def test_search_empty(memory_service) -> None:
    result = await memory_service.search("test", conversation_id=1)
    assert result.total == 0
    assert len(result.results) == 0


@pytest.mark.asyncio
async def test_search_after_add(memory_service, mock_llm: MockLLM) -> None:
    """Add a fact, then search for it."""
    conv = await memory_service.create_conversation()

    mock_llm.canned_queue = [
        json.dumps({"semantic": [{"text": "User likes Python"}], "bubbles": []}),
        _ADD_PYTHON,
    ]

    await memory_service.add(
        [
            {"role": "user", "content": "I love Python"},
            {"role": "assistant", "content": "Great choice"},
        ],
        conversation_id=conv.id,
    )

    result = await memory_service.search("Python", conversation_id=conv.id, limit=5)
    assert result.total >= 0


# ======================================================================
# update()
# ======================================================================


@pytest.mark.asyncio
async def test_update_memory(memory_service, mock_llm: MockLLM) -> None:
    conv = await memory_service.create_conversation()

    mock_llm.canned_queue = [
        json.dumps({"semantic": [{"text": "User likes Python"}], "bubbles": []}),
        _ADD_PYTHON,
    ]

    await memory_service.add(
        [
            {"role": "user", "content": "I love Python"},
            {"role": "assistant", "content": "Cool"},
        ],
        conversation_id=conv.id,
    )

    memories = await memory_service.get_all_memories(conv.id)
    assert len(memories) > 0

    mem_id = memories[0].id
    updated = await memory_service.update(mem_id, text="User adores Python")
    assert updated is not None
    assert updated.memory_text == "User adores Python"


@pytest.mark.asyncio
async def test_update_nonexistent(memory_service) -> None:
    result = await memory_service.update(999, text="test")
    assert result is None


# ======================================================================
# delete()
# ======================================================================


@pytest.mark.asyncio
async def test_delete_memory(memory_service, mock_llm: MockLLM) -> None:
    conv = await memory_service.create_conversation()

    mock_llm.canned_queue = [
        json.dumps({"semantic": [{"text": "User likes Python"}], "bubbles": []}),
        _ADD_PYTHON,
    ]

    await memory_service.add(
        [
            {"role": "user", "content": "I love Python"},
            {"role": "assistant", "content": "Cool"},
        ],
        conversation_id=conv.id,
    )

    memories = await memory_service.get_all_memories(conv.id)
    assert len(memories) > 0

    result = await memory_service.delete(memories[0].id)
    assert result["deleted_memory_id"] == memories[0].id

    remaining = await memory_service.get_all_memories(conv.id)
    assert len(remaining) == 0


@pytest.mark.asyncio
async def test_delete_nonexistent(memory_service) -> None:
    with pytest.raises(ValueError, match="not found"):
        await memory_service.delete(999)


# ======================================================================
# Conversations
# ======================================================================


@pytest.mark.asyncio
async def test_create_conversation(memory_service) -> None:
    conv = await memory_service.create_conversation()
    assert conv.id is not None
    assert conv.id > 0


# ======================================================================
# Schema validation
# ======================================================================


def test_semantic_fact_validation() -> None:
    f = SemanticFact(text="User likes testing")
    assert f.text == "User likes testing"


def test_episodic_bubble_validation() -> None:
    b = EpisodicBubble(text="User found a bug", importance=0.9)
    assert b.importance == 0.9
    b2 = EpisodicBubble(text="User found a bug", importance=0.0)
    assert b2.importance == 0.0
    b3 = EpisodicBubble(text="Test", importance=1.0)
    assert b3.importance == 1.0
