# Sprint

## Current Phase: 1 — Scaffolding

---

### Phase 1: Scaffolding
- [x] Create full directory structure (`src/`, `src/retrievers/`, `eval/`, `eval/results/`, `scripts/`, `tests/`, `data/`)
- [x] `docker-compose.yml` — Neo4j 5 Community + APOC plugin + agentmemory sidecar
- [x] `.env.example` — template with all required vars (incl. AGENTMEMORY_URL/SECRET)
- [x] `.gitignore` — ignore `.env`, `eval/results/`, `data/`, `.venv/`, `__pycache__/`
- [x] `requirements.txt` — pin all deps (incl. httpx for agentmemory REST)
- [x] `pyproject.toml` — optional uv config
- [ ] `README.md` — quick-start for teammates
- [ ] Commit: `"scaffold"`

---

### Phase 2: Foundations
- [x] `src/__init__.py`, `src/retrievers/__init__.py`, `tests/__init__.py`
- [x] `src/config.py` — Pydantic Settings, reads `.env`, exposes typed `Config` singleton
- [x] `src/schema.py` — `NODE_LABELS`, `RELATIONSHIP_TYPES` constants
- [x] `src/memory.py` — `AgentMemoryClient` (httpx wrapper: recall, store, ping)
- [x] `scripts/smoke_test.py` — Neo4j ping + iic-rag data path + agentmemory ping
- [ ] Verify: `docker compose up -d` succeeds; `python -m scripts.smoke_test` passes
- [ ] Commit: `"phase 2: foundations"`

---

### Phase 3: Graph Ingestion
- [x] `src/ingest.py`:
  - `load_urls(urls: list[str]) -> list[Document]` — WebBaseLoader per URL
  - `extract_graph(docs, config) -> list[GraphDocument]` — constrained schema via LLMGraphTransformer
  - `write_to_neo4j(graph_docs, config) -> IngestStats` — MERGE-based, normalizes names
  - `build_vector_index(docs, config)` — Neo4j vector index with HuggingFace embeddings
  - `ingest(urls, config)` — CLI entry point
- [ ] CLI: `python -m src.ingest --urls https://... https://...` works end-to-end
- [x] `scripts/inspect_graph.py` — node counts by label, top-degree nodes, orphan rate
- [ ] Manual Neo4j Browser inspection; iterate extraction prompts
- [ ] Commit: `"phase 3: ingestion"`

---

### Phase 4: Retrievers
- [x] `src/retrievers/vector.py` — `VectorRetriever` class (mirror iic-rag approach)
- [x] `src/retrievers/graph.py` — `GraphRetriever` class:
  - Cypher generation prompt referencing `schema.py` labels
  - `refresh_schema()` call post-ingest
  - Cypher label validation (fail closed on unknown labels)
- [x] `eval/questions.yaml` — 20 questions (7 lookup / 7 relationship / 6 filtering)
- [x] `eval/run_eval.py` — run each question through both retrievers, log to CSV
- [x] Tests: `tests/test_retrievers.py` (happy path + empty result for each)
- [ ] Commit: `"phase 4: retrievers"`

---

### Phase 5: LangGraph Agent
- [x] `src/prompts.py` — router, synthesizer (with `{memory_section}`), and Cypher generation prompts
- [x] `src/agent.py` — `StateGraph`:
  - `RouterState` Pydantic model (`question`, `memory_context`, `route`, `vector_results`, `graph_results`, `answer`)
  - `recall_node` — search agentmemory for relevant past Q&A (runs before routing)
  - `route_node` — LLM call → `RouteEnum` (vector / graph / hybrid)
  - `vector_node`, `graph_node`, `hybrid_node` — call retrievers
  - `synthesize_node` — final answer with inline citations + memory context
  - `store_node` — persist Q+route+A to agentmemory (runs after synthesis)
  - Conditional edges on `route`
- [x] `tests/test_agent.py` — mock AgentMemoryClient + LLM, verify routing + memory nodes
- [ ] LangSmith tracing via env vars (no code changes needed)
- [ ] Wire real VectorRetriever + GraphRetriever into agent nodes (phase 4 prerequisite)
- [ ] Re-run `eval/run_eval.py` through full agent; compare vs phase 4 single-retriever
- [ ] Commit: `"phase 5: agent"`

---

### Phase 6: Team UI
- [x] `src/ui.py` — Streamlit app:
  - Question input
  - Answer area with inline source markers
  - Expandable "Trace" section (route, retriever outputs)
  - Recent questions sidebar (session state)
- [x] `docker-compose.yml` — add `app` service (`depends_on: neo4j`, healthcheck)
- [x] `Dockerfile` — Python 3.12-slim, streamlit entrypoint
- [x] Basic auth via `UI_PASSWORD` env var (empty = no auth)
- [ ] `README.md` — team onboarding section (clone → `.env` → `docker compose up`)
- [ ] Commit: `"phase 6: ui + deploy"`
