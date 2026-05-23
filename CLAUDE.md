# IIC-GraphRAG

Hybrid GraphRAG for technical docs. Combines vector search with Neo4j knowledge graph via a cascade retrieval strategy, orchestrated by a LangGraph agent. **Read iic-rag data; never write to it.**

## Architecture

```
user question → recall_node (agentmemory)
                    │
                    ↓
              vector_node
                    │
         ┌──────────┴──────────┐
    results?                no results
         │                       │
         ↓                       ↓
   synthesize_node          graph_node
                                 │
                                 ↓
                           synthesize_node
                                 │
                                 ↓
                            store_node → END
```

**Cascade strategy:** vector runs first (fast). If it returns nothing, graph retrieval (Cypher QA) runs as fallback. No LLM router — zero extra token spend on routing.

## Tech Stack

| Concern | Choice |
|---|---|
| Graph DB | Neo4j 5 Community |
| Graph framework | langchain-neo4j |
| Entity extraction | langchain-experimental LLMGraphTransformer |
| Agent runtime | LangGraph |
| Embeddings | NVIDIA NIM (`nvidia/nv-embedqa-e5-v5`) |
| LLM (synthesis) | Groq `llama-3.3-70b-versatile` |
| Tracing | LangSmith |
| UI | Streamlit |

## Project Structure

```
iic-graphrag/
├── docker-compose.yml       # Neo4j service
├── .env / .env.example
├── requirements.txt / pyproject.toml
├── SPRINT.md                # Task tracker — check here for current phase
├── src/
│   ├── config.py            # Typed config (reads .env)
│   ├── schema.py            # Node/rel constants — single source of truth
│   ├── ingest.py            # iic-rag corpus → Neo4j graph
│   ├── prompts.py           # All LLM prompts
│   ├── agent.py             # LangGraph StateGraph
│   ├── retrievers/
│   │   ├── vector.py        # VectorRetriever
│   │   └── graph.py         # GraphRetriever (Cypher QA)
│   └── ui.py                # Streamlit app (phase 6)
├── eval/
│   ├── questions.yaml       # 20 benchmark questions
│   └── run_eval.py
├── scripts/
│   ├── smoke_test.py
│   ├── inspect_graph.py
│   └── reset_graph.py
└── tests/
    ├── test_schema.py
    ├── test_retrievers.py
    └── test_agent.py
```

## Schema (`src/schema.py` — single source of truth)

### Node labels
| Label | Example |
|---|---|
| Paper | "Attention Is All You Need" |
| Author | "Vaswani et al." |
| Concept | "self-attention" |
| Method | "Transformer architecture" |
| Dataset | "WMT-14 EN-DE" |
| Module | "torch.nn.Transformer" |

### Relationship types
| Type | From → To |
|---|---|
| AUTHORED_BY | Paper → Author |
| CITES | Paper → Paper |
| USES_METHOD | Paper → Method |
| EVALUATES_ON | Paper → Dataset |
| IMPORTS | Module → Module |
| MENTIONS_CONCEPT | Paper → Concept |

### Schema rules
- Lowercase + strip all entity names on insert (MERGE not CREATE)
- Every node: `source_doc` property (file path)
- Every relationship: `confidence` float + `evidence_chunk_id` string
- **Never add new types without explicit user confirmation** — log unknowns to `data/unmatched_entities.jsonl`

## Conventions

**Python style:** Type hints on every signature. `from __future__ import annotations` in every module. Pydantic v2 for inter-node data. f-strings only. Pathlib for paths. `logging` not `print` (scripts may use print).

**Imports:** stdlib → third-party → local, blank-line separated. No wildcards. Absolute imports (`from src.config import ...`).

**Error handling:** `neo4j.exceptions.Neo4jError` wraps Neo4j calls (log + re-raise). LLM calls use `tenacity` exponential backoff. Never swallow exceptions silently — log failures with doc path, append to `failures` list, continue.

**Testing:** pytest. Unit tests mock LLM + Neo4j. Integration tests hit real Neo4j on port 7688 (`docker-compose.test.yml`). Every retriever: 1 happy-path + 1 empty-result test.

**Cypher:** Triple-quoted strings, UPPERCASE keywords. Validate generated Cypher against schema labels before executing — fail loudly on unknown labels.

## Commands

```bash
# Stack
docker compose up -d
docker compose logs -f neo4j

# Python
source .venv/bin/activate
python -m scripts.smoke_test
python -m src.ingest --sample 20
python -m scripts.inspect_graph
python -m eval.run_eval
streamlit run src/ui.py

# Tests
pytest
pytest tests/test_retrievers.py -v
```

## Critical Pitfalls

1. **Entity duplication** — normalize (lowercase + strip) before every MERGE or Cypher will miss matches.
2. **Unconstrained extraction** — always pass `allowed_nodes` and `allowed_relationships` from `schema.py` to `LLMGraphTransformer`; open extraction creates unusable graphs.
3. **Stale schema cache** — call `graph.refresh_schema()` after every ingest or GraphCypherQAChain generates invalid Cypher.
4. **Cypher against unknown labels** — validate before executing; never let the LLM hallucinate a label.
5. **No eval set** — write `eval/questions.yaml` in phase 4 and run it after every meaningful change; "is this better?" must not be vibes-based.

---
**Task tracker:** `SPRINT.md` | **Team docs:** `README.md`
