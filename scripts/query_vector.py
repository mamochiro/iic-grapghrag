"""Search the vector index directly and print matching chunks."""
from __future__ import annotations

import sys

from src.config import get_config
from src.retrievers.vector import VectorRetriever


def main() -> None:
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Search: ")
    top_k = 5

    cfg = get_config()
    retriever = VectorRetriever(cfg)
    results = retriever.retrieve(query, top_k=top_k)

    print(f"\nVector search: {len(results)} result(s) for '{query}'\n")
    for i, chunk in enumerate(results, 1):
        print(f"[{i}] {chunk[:400]}")
        print()


if __name__ == "__main__":
    main()
