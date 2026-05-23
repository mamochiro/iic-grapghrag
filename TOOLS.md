# Tool Decisions

Why each library was chosen, file by file.

---

## `src/config.py`

| Import | Why |
|---|---|
| `pydantic-settings` `BaseSettings` | Reads `.env` into a typed `Config` class automatically — no manual `os.getenv()` scattered across the codebase. Missing required vars raise at startup, not mid-request. |
| `pydantic` `Field` | Declares field aliases (`NEO4J_URI` → `neo4j_uri`) and default values in one place. Type errors (e.g. `bool` field given `"yes"`) are caught at boot. |
| `functools.lru_cache` | Makes `get_config()` a singleton — `.env` is parsed once per process, not on every call. |

---

## `src/agent.py`

| Import | Why |
|---|---|
| `langgraph` `StateGraph` | Manages the multi-step pipeline (recall → router → [vector\|graph\|hybrid] → synthesize → store) as a graph with typed state. Conditional edges express cascade and routing cleanly without nested if/else. |
| `langchain_groq` `ChatGroq` | Free-tier LLM for synthesis only. Routing is handled by `detect_route` (keyword matching, zero LLM calls) so the only Groq spend is the final answer generation. |
| `pydantic` `BaseModel` | `RouterState` is a Pydantic model so LangGraph validates and merges node outputs (each node returns a `dict`; LangGraph patches only the keys present). |
| `asyncio` | `hybrid_node` uses `asyncio.gather` + `asyncio.to_thread` to run vector and graph retrieval concurrently, cutting hybrid latency roughly in half vs sequential calls. `rerank_node` also uses `asyncio.to_thread` so the CPU-bound cross-encoder doesn't block the event loop. |
| `sentence_transformers` `CrossEncoder` | Re-ranks all retrieved docs against the question using `cross-encoder/ms-marco-MiniLM-L-6-v2`. Runs locally — no API key, no token cost. The model is loaded once (module-level singleton) and reused across requests. |

---

## `src/retrievers/vector.py`

| Import | Why |
|---|---|
| `langchain_nvidia_ai_endpoints` `NVIDIAEmbeddings` | `nv-embedqa-e5-v5` is tuned specifically for retrieval QA — it ranks passages by relevance rather than pure semantic similarity, which improves recall on technical questions. |
| `langchain_neo4j` `Neo4jVector` | Stores and queries the vector index **inside Neo4j** — no separate vector database (Pinecone, Qdrant, Weaviate) needed. One service fewer to operate and the graph + vectors stay co-located. |

---

## `src/retrievers/graph.py`

| Import | Why |
|---|---|
| `langchain_neo4j` `Neo4jGraph` | Connects to Neo4j and exposes `refresh_schema()` — this must be called after every ingest or `GraphCypherQAChain` generates Cypher against a stale schema and hits unknown label errors. |
| `langchain_neo4j` `GraphCypherQAChain` | Translates a natural-language question into Cypher, executes it, and returns a plain-text answer. Handles the LLM ↔ Neo4j round-trip internally so the retriever stays simple. |
| `langchain_groq` `ChatGroq` | Same model as the synthesizer — generates the Cypher query from the question. Constrained by `CYPHER_GENERATION_PROMPT` to only use schema-valid labels, preventing hallucinated node types. |
| `src.prompts` `CYPHER_GENERATION_PROMPT` | Custom prompt that injects the live schema and forbids labels not in it — the primary guard against the LLM inventing Cypher against non-existent nodes. |

---

## `src/ingest.py`

| Import | Why |
|---|---|
| `langchain_community` `WebBaseLoader` | Fetches and strips HTML from a URL via BeautifulSoup — handles redirects, encoding, and basic JS-free pages without manual requests + parsing. |
| `langchain_community` `PyPDFLoader` | Parses PDF pages into Documents (one per page), preserving page metadata for source citations. |
| `langchain_community` `UnstructuredWordDocumentLoader` | Extracts text from `.docx`/`.doc` without requiring LibreOffice installed on the host. |
| `langchain_community` `TextLoader` | Reads plain `.txt`, `.md`, and `.rst` files with explicit encoding — used for Obsidian notes and uploaded text files. |
| `langchain_text_splitters` `RecursiveCharacterTextSplitter` | Chunks documents to stay within the 512-token limit of `nv-embedqa-e5-v5`. Splits on paragraph → sentence → word boundaries to preserve semantic coherence. |
| `langchain_experimental` `LLMGraphTransformer` | Extracts entities and relationships from raw text using an LLM. Constrained to your schema via `allowed_nodes` / `allowed_relationships` — open extraction creates unusable, over-populated graphs. |
| `langchain_groq` `ChatGroq` | Drives `LLMGraphTransformer` — free-tier LLM, sufficient for structured extraction with `ignore_tool_usage=True` (JSON-mode style output). |
| `langchain_nvidia_ai_endpoints` `NVIDIAEmbeddings` | Embeds chunks in batches of 10 with `_retry_on_rate_limit` backoff — NVIDIA NIM has strict rate limits on the free tier. |
| `langchain_neo4j` `Neo4jGraph` | MERGE-based graph writes (entity deduplication via lowercase normalization) + `refresh_schema()` after every write so the graph retriever always sees the current schema. |
| `langchain_neo4j` `Neo4jVector` | Writes chunk embeddings directly into Neo4j nodes (`VectorChunk` label) — keeps graph and vector data in one place. |
| `neo4j` `GraphDatabase` (raw driver) | Used for operations LangChain wrappers don't expose: `DROP INDEX`, `MATCH (n:VectorChunk) DETACH DELETE n`, and constraint management during full rebuilds. |
| `atlassian-python-api` `Confluence` | Handles Confluence Cloud auth (basic token) and paginates `get_all_pages_from_space` — the LangChain Confluence loader doesn't support all auth modes. |
| `python-gitlab` `gitlab` | Fetches README, wiki pages, and code files per project. Commit SHA caching skips unchanged projects on re-runs. Code file fetching is guarded by `GITLAB_CODE_PATHS` (must be non-empty to enable) and a `MAX_CODE_FILES = 200` hard limit per project to prevent unbounded API usage on large repos. |

---

## `docker-compose.yml`

| Service / Plugin | Why |
|---|---|
| `neo4j:5-community` | Hosts both the knowledge graph (Cypher queries) **and** the vector index in one process — no separate vector database needed. |
| APOC plugin | Provides `apoc.meta.stats()` used by the graph explorer panel in the UI to show node/relationship counts without a full `MATCH (n)` scan. |
| `app` service | Runs the Streamlit container so teammates don't need a local Python environment — just `docker compose up`. |

---

## `requirements.txt` — dependency groups at a glance

| Group | Packages | Purpose |
|---|---|---|
| LangChain core | `langchain`, `langchain-core`, `langchain-community`, `langchain-experimental` | Document loaders, splitters, graph transformer |
| Graph | `langchain-neo4j`, `neo4j` | Neo4j driver + LangChain wrappers for graph and vector ops |
| LLM — synthesis | `langchain-groq` | Free-tier chat model (Llama 3.3 70B) |
| LLM — embeddings | `langchain-nvidia-ai-endpoints` | Retrieval-tuned embedding model (nv-embedqa-e5-v5) |
| Agent runtime | `langgraph` | Pipeline graph with conditional edges and typed state |
| Tracing | `langsmith` | LangSmith tracing via env vars — zero code changes needed |
| Document parsing | `pypdf`, `python-docx`, `beautifulsoup4` | PDF, DOCX, and HTML ingestion |
| Data sources | `atlassian-python-api`, `python-gitlab` | Confluence and GitLab loaders |
| Config | `pydantic`, `pydantic-settings` | Typed config from `.env` |
| Memory sidecar | `httpx` | Async REST client for the agentmemory service |
| UI | `streamlit` | Web UI with no frontend code |
| Dev | `pytest`, `pytest-asyncio`, `python-dotenv` | Tests and local `.env` loading |
