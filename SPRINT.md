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
- [x] `README.md` — quick-start for teammates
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
- [x] `src/prompts.py` — synthesizer (with `{memory_section}`) + Cypher generation prompts + `NO_DATA_ANSWER` constant
- [x] `src/agent.py` — `StateGraph`:
  - `RouterState` Pydantic model (`question`, `memory_context`, `route`, `vector_results`, `graph_results`, `answer`, `retriever_path`)
  - `recall_node` — search agentmemory for relevant past Q&A (runs before routing)
  - `router_node` — keyword-based (`detect_route`), zero LLM calls, zero token cost
  - `vector_node`, `graph_ret`, `hybrid_node` (concurrent via `asyncio.gather`) — call retrievers
  - `synthesize_node` — final answer with inline citations + memory context
  - `no_data_node` — fixed response when both retrievers return nothing (no LLM call)
  - `store_node` — persist Q+path+A to agentmemory (runs after synthesis)
  - `RetrieverPath` enum (`vector | graph | hybrid | no_data`) — set from actual results, not route hint
  - Cascade safety net: vector → graph_ret if vector returns nothing
- [x] `tests/test_agent.py` — 20 unit tests: routing, cascade edges, memory nodes, no_data path (all mocked)
- [x] LangSmith tracing via env vars (no code changes needed)
- [x] Wire real VectorRetriever + GraphRetriever into agent nodes
- [ ] Re-run `eval/run_eval.py` through full agent; compare vs phase 4 single-retriever
- [ ] Commit: `"phase 5: agent"`

---

### Phase 6: Team UI
- [x] `src/ui.py` — Streamlit app:
  - Question input + answer area with inline source markers
  - Route badge (🔵 vector / 🟢 graph / 🟣 hybrid / ⚪ no data)
  - Expandable "Trace" section (memory context, vector results, graph results)
  - Recent questions sidebar (session state, last 20)
  - File upload panel (PDF, DOCX, TXT, MD) with vector-only checkbox
  - Obsidian vault ingestion panel
  - Graph data explorer (node counts, rel counts, top-connected nodes via APOC)
- [x] `docker-compose.yml` — add `app` service (`depends_on: neo4j`, healthcheck)
- [x] `Dockerfile` — Python 3.12-slim, streamlit entrypoint
- [x] Basic auth via `UI_PASSWORD` env var (empty = no auth)
- [x] `README.md` — team onboarding section (clone → `.env` → `docker compose up`)
- [ ] Commit: `"phase 6: ui + deploy"`

---

### Post-sprint fixes (applied)
- [x] Keyword router implemented (`_GRAPH_KEYWORDS` + `_HYBRID_KEYWORDS` sets)
- [x] `hybrid_node` runs both retrievers concurrently (`asyncio.gather`)
- [x] `" top "` keyword fixed (was `"top "`, matched "topology")
- [x] `MAX_CODE_FILES = 200` guard in `_load_gitlab_code_files`
- [x] `GITLAB_CODE_PATHS` default changed to `""` (opt-in, not opt-out)
- [x] `NO_DATA_ANSWER` moved to `prompts.py` as single source of truth
- [x] `VectorChunk` label forbidden in Cypher generation prompt
- [x] `SYNTHESIZER_PROMPT` instructed to never guess counts
- [x] Groq replaces NVIDIA NIM for all chat/extraction calls (rate limit + cost)
- [ ] Graph extraction: run `python -m src.ingest --force` after Groq rate limit resets to extract entity nodes from ingested Confluence pages
