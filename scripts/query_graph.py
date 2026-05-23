"""Ask the graph retriever directly — generates and runs Cypher, prints the result."""
from __future__ import annotations

import sys

from src.config import get_config
from src.retrievers.graph import GraphRetriever


def main() -> None:
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Graph query: ")

    cfg = get_config()
    retriever = GraphRetriever(cfg)
    results = retriever.retrieve(query)

    print(f"\nGraph retrieval: {len(results)} result(s) for '{query}'\n")
    for i, r in enumerate(results, 1):
        print(f"[{i}] {r}")


if __name__ == "__main__":
    main()
