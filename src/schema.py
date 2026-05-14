from __future__ import annotations

NODE_LABELS: list[str] = [
    "Paper",
    "Author",
    "Concept",
    "Method",
    "Dataset",
    "Module",
]

RELATIONSHIP_TYPES: list[str] = [
    "AUTHORED_BY",
    "CITES",
    "USES_METHOD",
    "EVALUATES_ON",
    "IMPORTS",
    "MENTIONS_CONCEPT",
]

UNMATCHED_LOG = "data/unmatched_entities.jsonl"
