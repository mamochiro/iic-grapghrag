from __future__ import annotations

import asyncio
import logging
import threading
from enum import Enum

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

from src.config import Config, get_config
from src.memory import AgentMemoryClient
from src.prompts import NO_DATA_ANSWER, SYNTHESIZER_PROMPT, build_memory_section
from src.retrievers.graph import GraphRetriever
from src.retrievers.vector import VectorRetriever

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-encoder re-ranker — local, free, thread-safe lazy init
# ---------------------------------------------------------------------------

_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_cross_encoder: CrossEncoder | None = None
_cross_encoder_lock = threading.Lock()

_llm: ChatGroq | None = None
_llm_lock = threading.Lock()


_cross_encoder_unavailable = False  # set True permanently after a load failure


def _get_cross_encoder() -> CrossEncoder | None:
    global _cross_encoder, _cross_encoder_unavailable
    if _cross_encoder_unavailable:
        return None
    if _cross_encoder is None:
        with _cross_encoder_lock:
            if _cross_encoder is None:
                try:
                    _cross_encoder = CrossEncoder(_CROSS_ENCODER_MODEL)
                except Exception as exc:
                    logger.warning("Cross-encoder unavailable, re-ranking disabled: %s", exc)
                    _cross_encoder_unavailable = True
                    return None
    return _cross_encoder


def _get_llm(config: Config) -> ChatGroq:
    global _llm
    if _llm is None:
        with _llm_lock:
            if _llm is None:
                _llm = ChatGroq(
                    model=config.groq_chat_model,
                    groq_api_key=config.groq_api_key,
                    max_tokens=2048,
                )
    return _llm


def _extract_source(doc: str) -> str:
    """Pull the [source] label out of '[source]\ntext' formatted docs."""
    if doc.startswith("[") and "]\n" in doc:
        return doc[1 : doc.index("]\n")]
    return "unknown"


def _rerank_with_scores(
    question: str, docs: list[str], top_k: int = 5
) -> tuple[list[str], list[dict]]:
    """Return (reranked_docs, score_records). Falls back gracefully if model unavailable."""
    if not docs:
        return [], []
    ce = _get_cross_encoder()
    if ce is None or len(docs) == 1:
        top = docs[:top_k]
        return top, [{"rank": i + 1, "source": _extract_source(d), "score": None} for i, d in enumerate(top)]
    raw: list[float] = ce.predict([(question, d) for d in docs])
    ranked = sorted(zip(raw, docs), key=lambda x: x[0], reverse=True)
    top = ranked[:top_k]
    records = [
        {
            "rank": i + 1,
            "score": round(float(s), 3),
            "source": _extract_source(d),
            "preview": (d[d.index("\n") + 1 : d.index("\n") + 151] if "\n" in d else d[:150]),
        }
        for i, (s, d) in enumerate(top)
    ]
    return [d for _, d in top], records

# ---------------------------------------------------------------------------
# Keyword router — free, zero API calls
# ---------------------------------------------------------------------------

# Questions where graph traversal is clearly needed
_GRAPH_KEYWORDS = {
    "how many", "list all", "who authored", "which papers", "cite", "cites",
    "authored by", "related to", "depends on", "imports", "uses method",
    "evaluates on", "mentions", "connected to", "linked to", "count",
    "most frequent", " top ", "what modules", "what components",
}

# Questions needing both semantic context + graph relationships
_HYBRID_KEYWORDS = {
    "compare", "difference between", "vs ", "versus", "both", "and also",
    "as well as", "after 20", "before 20", "published", "across",
}


def detect_route(question: str) -> str:
    q = question.lower()
    if any(k in q for k in _HYBRID_KEYWORDS):
        return "hybrid"
    if any(k in q for k in _GRAPH_KEYWORDS):
        return "graph"
    return "vector"


# ---------------------------------------------------------------------------
# State + enums
# ---------------------------------------------------------------------------

class RetrieverPath(str, Enum):
    vector = "vector"    # vector search used
    graph = "graph"      # graph traversal used
    hybrid = "hybrid"    # both used
    no_data = "no_data"  # both returned nothing


class RouterState(BaseModel):
    question: str
    route: str = "vector"
    route_reason: str = ""            # human-readable explanation of the routing decision
    memory_context: list[str] = Field(default_factory=list)
    retriever_path: RetrieverPath | None = None
    vector_results: list[str] = Field(default_factory=list)
    graph_results: list[str] = Field(default_factory=list)
    reranked_results: list[str] = Field(default_factory=list)
    rerank_scores: list[dict] = Field(default_factory=list)  # [{rank, score, source, preview}]
    answer: str = ""


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

async def recall_node(state: RouterState, memory: AgentMemoryClient) -> dict:
    hits = await memory.recall(state.question)
    return {"memory_context": hits}


def router_node(state: RouterState) -> dict:
    q = state.question.lower()
    for k in _HYBRID_KEYWORDS:
        if k in q:
            reason = f"keyword '{k.strip()}' matched → hybrid"
            logger.info("Router: '%s' → hybrid (via '%s')", state.question[:60], k.strip())
            return {"route": "hybrid", "route_reason": reason}
    for k in _GRAPH_KEYWORDS:
        if k in q:
            reason = f"keyword '{k.strip()}' matched → graph"
            logger.info("Router: '%s' → graph (via '%s')", state.question[:60], k.strip())
            return {"route": "graph", "route_reason": reason}
    return {"route": "vector", "route_reason": "no keywords matched → default vector"}


async def vector_node(state: RouterState, vector: VectorRetriever) -> dict:
    results = vector.retrieve(state.question)
    return {"vector_results": results}


async def graph_node(state: RouterState, graph: GraphRetriever) -> dict:
    results = graph.retrieve(state.question)
    return {"graph_results": results}


async def hybrid_node(
    state: RouterState, vector: VectorRetriever, graph: GraphRetriever
) -> dict:
    v_results, g_results = await asyncio.gather(
        asyncio.to_thread(vector.retrieve, state.question),
        asyncio.to_thread(graph.retrieve, state.question),
    )
    return {"vector_results": v_results, "graph_results": g_results}


async def rerank_node(state: RouterState) -> dict:
    all_docs = state.vector_results + state.graph_results
    reranked, scores = await asyncio.to_thread(_rerank_with_scores, state.question, all_docs)
    logger.info("Reranker: %d → %d docs", len(all_docs), len(reranked))
    return {"reranked_results": reranked, "rerank_scores": scores}


async def synthesize_node(state: RouterState, config: Config) -> dict:
    llm = _get_llm(config)
    all_docs = state.reranked_results or (state.vector_results + state.graph_results)
    docs_text = "\n\n".join(all_docs) if all_docs else "(no retrieved documents)"
    memory_section = build_memory_section(state.memory_context)
    prompt = SYNTHESIZER_PROMPT.format(
        memory_section=memory_section,
        docs=docs_text,
        question=state.question,
    )
    response = await llm.ainvoke([HumanMessage(content=prompt)])

    # Set retriever_path based on what actually returned results
    if state.vector_results and state.graph_results:
        path = RetrieverPath.hybrid
    elif state.graph_results:
        path = RetrieverPath.graph
    elif state.vector_results:
        path = RetrieverPath.vector
    else:
        path = RetrieverPath.no_data

    return {"answer": response.content.strip(), "retriever_path": path}


async def no_data_node(_state: RouterState) -> dict:
    return {"answer": NO_DATA_ANSWER, "retriever_path": RetrieverPath.no_data}


async def store_node(state: RouterState, memory: AgentMemoryClient) -> dict:
    record = f"Q: {state.question}\nPath: {state.retriever_path}\nA: {state.answer}"
    await memory.store(record)
    return {}


# ---------------------------------------------------------------------------
# Edge functions
# ---------------------------------------------------------------------------

def _after_router_edge(state: RouterState) -> str:
    return state.route  # "vector" | "graph" | "hybrid"


def _after_vector_edge(state: RouterState) -> str:
    """Cascade safety net: if vector found nothing, try graph."""
    return "rerank" if state.vector_results else "graph_ret"


def _after_graph_edge(state: RouterState) -> str:
    """If graph also returned nothing, short-circuit (skip LLM)."""
    return "rerank" if state.graph_results else "no_data"


def _after_hybrid_edge(state: RouterState) -> str:
    """If hybrid found nothing at all, short-circuit."""
    return "rerank" if (state.vector_results or state.graph_results) else "no_data"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph(config: Config | None = None) -> StateGraph:
    cfg = config or get_config()
    memory = AgentMemoryClient(cfg)
    vector = VectorRetriever(cfg)
    graph_ret = GraphRetriever(cfg)

    graph = StateGraph(RouterState)

    async def _recall(s: RouterState) -> dict:
        return await recall_node(s, memory)

    async def _vector(s: RouterState) -> dict:
        return await vector_node(s, vector)

    async def _graph_ret(s: RouterState) -> dict:
        return await graph_node(s, graph_ret)

    async def _hybrid(s: RouterState) -> dict:
        return await hybrid_node(s, vector, graph_ret)

    async def _synthesize(s: RouterState) -> dict:
        return await synthesize_node(s, cfg)

    async def _store(s: RouterState) -> dict:
        return await store_node(s, memory)

    graph.add_node("recall", _recall)
    graph.add_node("router", router_node)
    graph.add_node("vector", _vector)
    graph.add_node("graph_ret", _graph_ret)
    graph.add_node("hybrid", _hybrid)
    graph.add_node("rerank", rerank_node)
    graph.add_node("no_data", no_data_node)
    graph.add_node("synthesize", _synthesize)
    graph.add_node("store", _store)

    graph.add_edge(START, "recall")
    graph.add_edge("recall", "router")
    graph.add_conditional_edges(
        "router",
        _after_router_edge,
        {"vector": "vector", "graph": "graph_ret", "hybrid": "hybrid"},
    )
    # vector path: cascade to graph if empty, otherwise rerank
    graph.add_conditional_edges(
        "vector",
        _after_vector_edge,
        {"rerank": "rerank", "graph_ret": "graph_ret"},
    )
    # graph path: rerank if results, no_data if empty
    graph.add_conditional_edges(
        "graph_ret",
        _after_graph_edge,
        {"rerank": "rerank", "no_data": "no_data"},
    )
    # hybrid path: rerank if any results, no_data if both empty
    graph.add_conditional_edges(
        "hybrid",
        _after_hybrid_edge,
        {"rerank": "rerank", "no_data": "no_data"},
    )
    graph.add_edge("rerank", "synthesize")
    graph.add_edge("no_data", "store")
    graph.add_edge("synthesize", "store")
    graph.add_edge("store", END)

    return graph


def compile_agent(config: Config | None = None):
    return build_graph(config).compile()
