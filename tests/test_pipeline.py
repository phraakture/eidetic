"""Unit tests for the extraction and classification pipeline."""

from __future__ import annotations

import json

import pytest

from eidetic.memory.pipeline.classifier import ExistingMemory, ToolClassifier
from eidetic.memory.pipeline.extractor import ExtractionInput, Extractor
from tests.conftest import MockLLM

# ======================================================================
# Extractor
# ======================================================================


@pytest.mark.asyncio
async def test_extractor_returns_empty_on_empty_input(mock_llm: MockLLM) -> None:
    mock_llm.canned = json.dumps({"semantic": [], "bubbles": []})
    ext = Extractor(mock_llm)
    inp = ExtractionInput(
        latest_interaction="USER: hello\nASSISTANT: hi",
        summary_text="",
        recent_messages="",
    )
    result = await ext.extract(inp)
    assert len(result.semantic) == 0
    assert len(result.bubbles) == 0


@pytest.mark.asyncio
async def test_extractor_parses_semantic_and_bubbles(mock_llm: MockLLM) -> None:
    mock_llm.canned = json.dumps(
        {
            "semantic": [{"text": "User likes Python"}],
            "bubbles": [{"text": "User is debugging JWT issue", "importance": 0.8}],
        }
    )
    ext = Extractor(mock_llm)
    inp = ExtractionInput(
        latest_interaction="USER: I love Python\nASSISTANT: Great!",
        summary_text="",
        recent_messages="",
    )
    result = await ext.extract(inp)
    assert len(result.semantic) == 1
    assert result.semantic[0].text == "User likes Python"
    assert len(result.bubbles) == 1
    assert result.bubbles[0].text == "User is debugging JWT issue"
    assert result.bubbles[0].importance == 0.8


@pytest.mark.asyncio
async def test_extractor_graciously_handles_llm_failure(mock_llm: MockLLM) -> None:
    mock_llm.canned = "not valid json"
    ext = Extractor(mock_llm)
    inp = ExtractionInput(
        latest_interaction="USER: test\nASSISTANT: test",
        summary_text="",
        recent_messages="",
    )
    result = await ext.extract(inp)
    assert len(result.semantic) == 0
    assert len(result.bubbles) == 0


@pytest.mark.asyncio
async def test_extract_strict_raises_on_bad_json(mock_llm: MockLLM) -> None:
    mock_llm.canned = "invalid"
    ext = Extractor(mock_llm)
    inp = ExtractionInput(
        latest_interaction="USER: x\nASSISTANT: y",
        summary_text="",
        recent_messages="",
    )
    from eidetic.core.llm.base import LLMError

    with pytest.raises(LLMError):
        await ext.extract_strict(inp)


# ======================================================================
# ToolClassifier
# ======================================================================


@pytest.mark.asyncio
async def test_classifier_returns_add_when_no_similar(mock_llm: MockLLM) -> None:
    mock_llm.canned = json.dumps({"action": "ADD", "memory_id": None, "text": "User likes Python"})
    clf = ToolClassifier(mock_llm)
    result = await clf.classify("User likes Python", [])
    assert result.action == "ADD"
    assert result.text == "User likes Python"
    assert not result.fallback


@pytest.mark.asyncio
async def test_classifier_returns_noop_for_duplicate(mock_llm: MockLLM) -> None:
    mock_llm.canned = json.dumps({"action": "NOOP", "memory_id": None, "text": None})
    clf = ToolClassifier(mock_llm)
    result = await clf.classify(
        "User likes Python",
        [ExistingMemory(id=1, text="User loves Python")],
    )
    assert result.action == "NOOP"
    assert not result.fallback


@pytest.mark.asyncio
async def test_classifier_returns_update(mock_llm: MockLLM) -> None:
    mock_llm.canned = json.dumps(
        {
            "action": "UPDATE",
            "memory_id": 1,
            "text": "User is expert in Python with 5 years",
        }
    )
    clf = ToolClassifier(mock_llm)
    result = await clf.classify(
        "User is expert in Python with 5 years",
        [ExistingMemory(id=1, text="User knows Python")],
    )
    assert result.action == "UPDATE"
    assert result.memory_id == 1
    assert not result.fallback


@pytest.mark.asyncio
async def test_classifier_falls_back_to_add_on_error(mock_llm: MockLLM) -> None:
    mock_llm.canned = "garbage"
    clf = ToolClassifier(mock_llm)
    result = await clf.classify("User likes Go", [])
    assert result.action == "ADD"
    assert result.text == "User likes Go"
    assert result.fallback


@pytest.mark.asyncio
async def test_classifier_downgrades_update_without_memory_id(mock_llm: MockLLM) -> None:
    mock_llm.canned = json.dumps({"action": "UPDATE", "memory_id": None, "text": "User likes Rust"})
    clf = ToolClassifier(mock_llm)
    result = await clf.classify_strict("User likes Rust", [])
    # Should be downgraded to ADD
    assert result.action == "ADD"
    assert result.text == "User likes Rust"


@pytest.mark.asyncio
async def test_classify_strict_raises_on_empty_candidate(mock_llm: MockLLM) -> None:
    clf = ToolClassifier(mock_llm)
    with pytest.raises(ValueError, match="empty"):
        await clf.classify_strict("", [])
