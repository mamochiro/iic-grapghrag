from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent import (
    RetrieverPath,
    RouterState,
    _after_graph_edge,
    _after_hybrid_edge,
    _after_vector_edge,
    detect_route,
    no_data_node,
    recall_node,
    rerank_node,
    router_node,
    store_node,
)
from src.memory import AgentMemoryClient


@pytest.fixture
def mock_memory() -> AgentMemoryClient:
    m = MagicMock(spec=AgentMemoryClient)
    m.recall = AsyncMock(return_value=["Past Q: what is attention? A: self-attention mechanism"])
    m.store = AsyncMock(return_value=None)
    return m


# ── recall_node ───────────────────────────────────────────────────────────────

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


# ── router_node + detect_route ────────────────────────────────────────────────

def test_detect_route_graph_keywords():
    assert detect_route("how many components in project iic") == "graph"
    assert detect_route("who authored the transformer paper?") == "graph"
    assert detect_route("which papers cite BERT?") == "graph"
    assert detect_route("list all modules") == "graph"
    assert detect_route("count the datasets") == "graph"


def test_detect_route_hybrid_keywords():
    assert detect_route("compare vector and graph retrieval") == "hybrid"
    assert detect_route("methods used after 2020") == "hybrid"
    assert detect_route("encoder vs decoder models") == "hybrid"


def test_detect_route_vector_default():
    assert detect_route("what is self-attention?") == "vector"
    assert detect_route("explain the IIC dashboard") == "vector"
    assert detect_route("how does OTP verification work?") == "vector"


def test_router_node_sets_route():
    state = RouterState(question="how many modules in iic?")
    result = router_node(state)
    assert result["route"] == "graph"


# ── store_node ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_store_node_records_question_and_path(mock_memory):
    state = RouterState(
        question="what is BERT?",
        retriever_path=RetrieverPath.vector,
        answer="BERT is a bidirectional transformer.",
    )
    await store_node(state, mock_memory)
    mock_memory.store.assert_awaited_once()
    stored = mock_memory.store.call_args[0][0]
    assert "what is BERT?" in stored
    assert "vector" in stored


# ── cascade edge functions ────────────────────────────────────────────────────

def test_after_vector_edge_rerank_when_results():
    state = RouterState(question="q", vector_results=["doc chunk"])
    assert _after_vector_edge(state) == "rerank"


def test_after_vector_edge_fallback_to_graph_when_empty():
    state = RouterState(question="q", vector_results=[])
    assert _after_vector_edge(state) == "graph_ret"


def test_after_graph_edge_rerank_when_results():
    state = RouterState(question="q", graph_results=["graph answer"])
    assert _after_graph_edge(state) == "rerank"


def test_after_graph_edge_no_data_when_empty():
    state = RouterState(question="q", graph_results=[])
    assert _after_graph_edge(state) == "no_data"


def test_after_hybrid_edge_rerank_when_any_results():
    state = RouterState(question="q", vector_results=["v"], graph_results=[])
    assert _after_hybrid_edge(state) == "rerank"

    state = RouterState(question="q", vector_results=[], graph_results=["g"])
    assert _after_hybrid_edge(state) == "rerank"


def test_after_hybrid_edge_no_data_when_both_empty():
    state = RouterState(question="q", vector_results=[], graph_results=[])
    assert _after_hybrid_edge(state) == "no_data"


# ── rerank_node ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_rerank_node_returns_reranked_results():
    from unittest.mock import patch
    docs = ["doc about transformers", "unrelated content", "attention mechanism paper"]
    state = RouterState(question="what is attention?", vector_results=docs)
    fake_scores = [{"rank": 1, "score": 0.9, "source": "s1", "preview": "p1"},
                   {"rank": 2, "score": 0.5, "source": "s2", "preview": "p2"}]
    with patch("src.agent._rerank_with_scores", return_value=(docs[:2], fake_scores)):
        result = await rerank_node(state)
    assert "reranked_results" in result
    assert len(result["reranked_results"]) == 2
    assert "rerank_scores" in result
    assert result["rerank_scores"] == fake_scores


@pytest.mark.asyncio
async def test_rerank_node_merges_vector_and_graph_results():
    from unittest.mock import patch
    state = RouterState(
        question="q",
        vector_results=["v1", "v2"],
        graph_results=["g1"],
    )
    with patch("src.agent._rerank_with_scores", return_value=(["v1", "g1"], [])) as mock_rerank:
        result = await rerank_node(state)
    mock_rerank.assert_called_once_with("q", ["v1", "v2", "g1"])


# ── no_data_node ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_no_data_node_returns_fixed_answer():
    from src.prompts import NO_DATA_ANSWER
    state = RouterState(question="unrelated question")
    result = await no_data_node(state)
    assert result["answer"] == NO_DATA_ANSWER
    assert result["retriever_path"] == RetrieverPath.no_data
