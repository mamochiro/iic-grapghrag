from __future__ import annotations

import logging
from enum import Enum
from typing import Annotated

from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.config import Config, get_config
from src.memory import AgentMemoryClient
from src.prompts import ROUTER_PROMPT, SYNTHESIZER_PROMPT, build_memory_section
from src.retrievers.graph import GraphRetriever
from src.retrievers.vector import VectorRetriever

logger = logging.getLogger(__name__)


class RouteEnum(str, Enum):
    vector = "vector"
    graph = "graph"
    hybrid = "hybrid"


class RouterState(BaseModel):
    question: str
    memory_context: list[str] = Field(default_factory=list)
    route: RouteEnum | None = None
    vector_results: list[str] = Field(default_factory=list)
    graph_results: list[str] = Field(default_factory=list)
    answer: str = ""


def _get_llm(config: Config) -> ChatNVIDIA:
    return ChatNVIDIA(
        model=config.nvidia_chat_model,
        api_key=config.nvidia_api_key,
        max_tokens=2048,
    )


async def recall_node(state: RouterState, memory: AgentMemoryClient) -> dict:
    hits = await memory.recall(state.question)
    return {"memory_context": hits}


async def route_node(state: RouterState, config: Config) -> dict:
    llm = _get_llm(config)
    prompt = ROUTER_PROMPT.format(question=state.question)
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    raw = response.content.strip().lower()
    try:
        route = RouteEnum(raw)
    except ValueError:
        logger.warning("Unexpected route value %r, defaulting to hybrid", raw)
        route = RouteEnum.hybrid
    return {"route": route}


async def vector_node(state: RouterState, vector: VectorRetriever) -> dict:
    results = vector.retrieve(state.question)
    return {"vector_results": results}


async def graph_node(state: RouterState, graph: GraphRetriever) -> dict:
    results = graph.retrieve(state.question)
    return {"graph_results": results}


async def hybrid_node(
    state: RouterState, vector: VectorRetriever, graph: GraphRetriever
) -> dict:
    v = await vector_node(state, vector)
    g = await graph_node(state, graph)
    return {"vector_results": v["vector_results"], "graph_results": g["graph_results"]}


async def synthesize_node(state: RouterState, config: Config) -> dict:
    llm = _get_llm(config)
    all_docs = state.vector_results + state.graph_results
    docs_text = "\n\n".join(all_docs) if all_docs else "(no retrieved documents)"
    memory_section = build_memory_section(state.memory_context)
    prompt = SYNTHESIZER_PROMPT.format(
        memory_section=memory_section,
        docs=docs_text,
        question=state.question,
    )
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return {"answer": response.content.strip()}


async def store_node(state: RouterState, memory: AgentMemoryClient) -> dict:
    record = f"Q: {state.question}\nRoute: {state.route}\nA: {state.answer}"
    await memory.store(record)
    return {}


def _route_edge(state: RouterState) -> str:
    if state.route == RouteEnum.vector:
        return "vector"
    if state.route == RouteEnum.graph:
        return "graph_ret"
    return "hybrid"


def build_graph(config: Config | None = None) -> StateGraph:
    cfg = config or get_config()
    memory = AgentMemoryClient(cfg)
    vector = VectorRetriever(cfg)
    graph_ret = GraphRetriever(cfg)

    graph = StateGraph(RouterState)

    async def _recall(s: RouterState) -> dict:
        return await recall_node(s, memory)

    async def _route(s: RouterState) -> dict:
        return await route_node(s, cfg)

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
    graph.add_node("route", _route)
    graph.add_node("vector", _vector)
    graph.add_node("graph_ret", _graph_ret)
    graph.add_node("hybrid", _hybrid)
    graph.add_node("synthesize", _synthesize)
    graph.add_node("store", _store)

    graph.add_edge(START, "recall")
    graph.add_edge("recall", "route")
    graph.add_conditional_edges(
        "route",
        _route_edge,
        {
            "vector": "vector",
            "graph": "graph_ret",
            "hybrid": "hybrid",
        },
    )
    graph.add_edge("vector", "synthesize")
    graph.add_edge("graph_ret", "synthesize")
    graph.add_edge("hybrid", "synthesize")
    graph.add_edge("synthesize", "store")
    graph.add_edge("store", END)

    return graph


def compile_agent(config: Config | None = None):
    return build_graph(config).compile()
