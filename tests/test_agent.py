from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agent import RouteEnum, RouterState, recall_node, route_node, store_node
from src.memory import AgentMemoryClient


@pytest.fixture
def mock_memory() -> AgentMemoryClient:
    m = MagicMock(spec=AgentMemoryClient)
    m.recall = AsyncMock(return_value=["Past Q: what is attention? A: self-attention mechanism"])
    m.store = AsyncMock(return_value=None)
    return m


@pytest.mark.asyncio
async def test_recall_node_populates_memory_context(mock_memory):
    state = RouterState(question="explain transformers")
    result = await recall_node(state, mock_memory)
    assert "memory_context" in result
    assert len(result["memory_context"]) == 1
    mock_memory.recall.assert_awaited_once_with("explain transformers")


@pytest.mark.asyncio
async def test_recall_node_empty_on_no_hits(mock_memory):
    mock_memory.recall = AsyncMock(return_value=[])
    state = RouterState(question="unknown topic")
    result = await recall_node(state, mock_memory)
    assert result["memory_context"] == []


@pytest.mark.asyncio
async def test_store_node_calls_memory(mock_memory):
    state = RouterState(
        question="what is BERT?",
        route=RouteEnum.vector,
        answer="BERT is a bidirectional transformer.",
    )
    await store_node(state, mock_memory)
    mock_memory.store.assert_awaited_once()
    stored = mock_memory.store.call_args[0][0]
    assert "what is BERT?" in stored
    assert "vector" in stored


@pytest.mark.asyncio
async def test_route_node_defaults_to_hybrid_on_bad_response():
    from src.config import Config

    cfg = MagicMock(spec=Config)
    cfg.anthropic_api_key = "test"

    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "  UNKNOWN_ROUTE  "
    mock_llm.ainvoke = AsyncMock(return_value=mock_response)

    with patch("src.agent._get_llm", return_value=mock_llm):
        state = RouterState(question="test question")
        result = await route_node(state, cfg)
        assert result["route"] == RouteEnum.hybrid
