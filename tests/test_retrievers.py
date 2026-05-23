from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.config import Config
from src.retrievers.graph import GraphRetriever
from src.retrievers.vector import VectorRetriever


@pytest.fixture
def mock_config() -> Config:
    cfg = MagicMock(spec=Config)
    cfg.neo4j_uri = "bolt://localhost:7688"
    cfg.neo4j_username = "neo4j"
    cfg.neo4j_password = "password"
    cfg.nvidia_api_key = "test-key"
    cfg.nvidia_embedding_model = "nvidia/nv-embedqa-e5-v5"
    cfg.groq_api_key = "test-groq-key"
    cfg.groq_chat_model = "llama-3.3-70b-versatile"
    return cfg


# ── VectorRetriever ───────────────────────────────────────────────────────────

@pytest.fixture
def vector_retriever(mock_config):
    with patch("src.retrievers.vector.NVIDIAEmbeddings"), \
         patch("src.retrievers.vector.Neo4jVector") as mock_store_cls:
        mock_store_cls.return_value = MagicMock()
        retriever = VectorRetriever(mock_config)
        retriever._store = mock_store_cls.return_value
        yield retriever


def test_vector_retriever_happy_path(vector_retriever):
    doc = Document(page_content="self-attention lets tokens attend to each other", metadata={"source_doc": "paper.pdf"})
    vector_retriever._store.similarity_search.return_value = [doc]

    results = vector_retriever.retrieve("how does self-attention work?")

    assert len(results) == 1
    assert "self-attention" in results[0]
    assert "paper.pdf" in results[0]
    vector_retriever._store.similarity_search.assert_called_once_with("how does self-attention work?", k=5)


def test_vector_retriever_empty_result(vector_retriever):
    vector_retriever._store.similarity_search.return_value = []

    results = vector_retriever.retrieve("completely unknown query xyz")

    assert results == []


def test_vector_retriever_returns_empty_on_exception(vector_retriever):
    vector_retriever._store.similarity_search.side_effect = RuntimeError("Neo4j unreachable")

    results = vector_retriever.retrieve("anything")

    assert results == []


# ── GraphRetriever ────────────────────────────────────────────────────────────

@pytest.fixture
def graph_retriever(mock_config):
    with patch("src.retrievers.graph.Neo4jGraph") as mock_graph_cls, \
         patch("src.retrievers.graph.ChatGroq"), \
         patch("src.retrievers.graph.GraphCypherQAChain") as mock_chain_cls:
        mock_graph_cls.return_value = MagicMock()
        mock_chain_cls.from_llm.return_value = MagicMock()
        retriever = GraphRetriever(mock_config)
        yield retriever


def test_graph_retriever_happy_path(graph_retriever):
    graph_retriever._chain.invoke.return_value = {
        "result": "Vaswani et al. authored Attention Is All You Need."
    }

    results = graph_retriever.retrieve("who authored the attention paper?")

    assert len(results) == 1
    assert "Vaswani" in results[0]
    graph_retriever._chain.invoke.assert_called_once_with({"query": "who authored the attention paper?"})


def test_graph_retriever_empty_result(graph_retriever):
    graph_retriever._chain.invoke.return_value = {"result": ""}

    results = graph_retriever.retrieve("question with no graph answer")

    assert results == []


def test_graph_retriever_returns_empty_on_exception(graph_retriever):
    graph_retriever._chain.invoke.side_effect = RuntimeError("Cypher failed")

    results = graph_retriever.retrieve("anything")

    assert results == []
