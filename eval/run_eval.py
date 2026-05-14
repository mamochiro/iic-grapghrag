"""Run benchmark questions through retrievers and log results to CSV."""
from __future__ import annotations

import argparse
import csv
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from src.config import get_config
from src.retrievers.graph import GraphRetriever
from src.retrievers.vector import VectorRetriever

logger = logging.getLogger(__name__)

QUESTIONS_FILE = Path(__file__).parent / "questions.yaml"
RESULTS_DIR = Path(__file__).parent / "results"


def load_questions() -> list[dict]:
    with QUESTIONS_FILE.open() as f:
        data = yaml.safe_load(f)
    return data["questions"]


def run_retriever(retriever: VectorRetriever | GraphRetriever, question: str) -> tuple[list[str], float]:
    start = time.monotonic()
    results = retriever.retrieve(question)
    latency_ms = (time.monotonic() - start) * 1000
    return results, latency_ms


def preview(results: list[str], max_chars: int = 200) -> str:
    if not results:
        return ""
    text = results[0].replace("\n", " ")
    return text[:max_chars] + ("…" if len(text) > max_chars else "")


def write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "id", "category", "question", "expected_retriever",
        "retriever", "latency_ms", "result_count", "top_result_preview",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict]) -> None:
    by_retriever: dict[str, list[float]] = defaultdict(list)
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in rows:
        r = row["retriever"]
        by_retriever[r].append(row["latency_ms"])
        by_category[row["category"]][r] += row["result_count"]

    print("\n── Latency summary ──────────────────────────────")
    for r, latencies in sorted(by_retriever.items()):
        avg = sum(latencies) / len(latencies)
        print(f"  {r:<8}  avg {avg:6.0f} ms  over {len(latencies)} questions")

    print("\n── Result count by category ─────────────────────")
    for cat, counts in sorted(by_category.items()):
        parts = "  ".join(f"{r}={n}" for r, n in sorted(counts.items()))
        print(f"  {cat:<12}  {parts}")
    print()


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Run eval benchmark")
    parser.add_argument(
        "--retrievers",
        nargs="+",
        choices=["vector", "graph", "both"],
        default=["both"],
        help="Which retrievers to evaluate (default: both)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=["lookup", "relationship", "filtering"],
        help="Filter to specific question categories",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        metavar="ID",
        help="Filter to specific question IDs (e.g. L01 R03)",
    )
    args = parser.parse_args()

    run_retrievers: set[str] = set()
    for r in args.retrievers:
        if r == "both":
            run_retrievers.update({"vector", "graph"})
        else:
            run_retrievers.add(r)

    config = get_config()
    retrievers: dict[str, VectorRetriever | GraphRetriever] = {}
    if "vector" in run_retrievers:
        print("Initialising VectorRetriever…")
        retrievers["vector"] = VectorRetriever(config)
    if "graph" in run_retrievers:
        print("Initialising GraphRetriever…")
        retrievers["graph"] = GraphRetriever(config)

    questions = load_questions()
    if args.categories:
        questions = [q for q in questions if q["category"] in args.categories]
    if args.ids:
        ids = {i.upper() for i in args.ids}
        questions = [q for q in questions if q["id"].upper() in ids]

    if not questions:
        print("No questions matched the filters.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"eval_{timestamp}.csv"

    rows: list[dict] = []
    total = len(questions) * len(retrievers)
    done = 0

    for q in questions:
        for retriever_name, retriever in retrievers.items():
            done += 1
            print(f"[{done}/{total}] {q['id']} via {retriever_name}…", end=" ", flush=True)
            results, latency_ms = run_retriever(retriever, q["question"])
            print(f"{latency_ms:.0f} ms  ({len(results)} results)")
            rows.append({
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_retriever": q.get("expected_retriever", ""),
                "retriever": retriever_name,
                "latency_ms": round(latency_ms, 1),
                "result_count": len(results),
                "top_result_preview": preview(results),
            })

    write_csv(rows, out_path)
    print(f"\nResults written to {out_path}")
    print_summary(rows)


if __name__ == "__main__":
    main()
