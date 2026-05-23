"""Interactive prompt: ask the full agent and print every step of the result."""
from __future__ import annotations

import asyncio
import sys

from src.agent import RetrieverPath, compile_agent


async def ask(question: str) -> None:
    print(f"\nQuestion: {question}")
    print("-" * 60)

    agent = compile_agent()
    result = await agent.ainvoke({"question": question})

    path: RetrieverPath | None = result.get("retriever_path")
    answer: str = result.get("answer", "")
    route_reason: str = result.get("route_reason", "")
    rerank_scores: list[dict] = result.get("rerank_scores", [])
    vector_results: list[str] = result.get("vector_results", [])
    graph_results: list[str] = result.get("graph_results", [])
    memory_context: list[str] = result.get("memory_context", [])

    print(f"Path     : {path}")
    print(f"Routing  : {route_reason}")
    print(f"\nAnswer:\n{answer}")

    if rerank_scores:
        print(f"\nRe-ranking scores ({len(rerank_scores)} kept):")
        for s in rerank_scores:
            score_str = f"{s['score']:.3f}" if s.get("score") is not None else "n/a"
            print(f"  [{s['rank']}] score={score_str}  source={s['source']}")
            print(f"       {s.get('preview', '')[:120]}")

    if memory_context:
        print(f"\nMemory context ({len(memory_context)} hit(s)):")
        for i, m in enumerate(memory_context, 1):
            print(f"  [{i}] {m[:120]}")

    if vector_results:
        print(f"\nVector results ({len(vector_results)} chunk(s)):")
        for i, r in enumerate(vector_results, 1):
            print(f"  [{i}] {r[:200]}")

    if graph_results:
        print(f"\nGraph results ({len(graph_results)} result(s)):")
        for i, r in enumerate(graph_results, 1):
            print(f"  [{i}] {r[:200]}")

    if not vector_results and not graph_results:
        print("\nNo retrieval results — both retrievers returned empty.")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Question: ")
    asyncio.run(ask(q))
