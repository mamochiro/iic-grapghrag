# IIC GraphRAG

A question-answering system for technical documentation. Ask a question in plain English and get an answer with sources — backed by a knowledge graph and semantic search.

---

## What is this?

Most AI search systems find documents that *look similar* to your question (vector search). This system also understands *relationships* between things — which paper cites which, which method is used by which model, which concept links to which — using a knowledge graph stored in Neo4j.

When you ask a question, the agent uses a **keyword router** to pick the best retrieval path, with a cascade safety net:

```
Your question
     │
     ▼
 recall past Q&A (agentmemory)
     │
     ▼
 keyword router (zero cost — no LLM call)
     │
     ├── "how many", "list all", "who authored"… → graph search (Cypher)
     │                                                    │
     ├── "compare", "vs", "both"…              → hybrid  │  (both run concurrently)
     │                                                    │
     └── everything else                       → vector search
                                                         │
                                               no results? → graph search (cascade fallback)
                                                         │
                                               still nothing? → fixed "no data" response
                                                         │
                                                         ▼
                                                  Synthesizer (LLM)
                                                  ← answers from retrieved context only
                                                  ← cites sources inline
                                                         │
                                                         ▼
                                                  store to memory
```

**Keyword router** — inspects the question for signal words and picks vector / graph / hybrid. Zero API calls.
**Cascade safety net** — if vector returns nothing, graph runs automatically as fallback.
**Hard short-circuit** — if both return nothing, a fixed response is returned without any LLM call.

---

## Prerequisites

| Tool | Version | What for |
|---|---|---|
| Docker + Docker Compose | v24+ | Neo4j database + app container |
| Python | 3.12 | Local scripts and tests |
| NVIDIA NIM account | free tier | Embeddings + LLM (build.nvidia.com) |

---

## Quick start

### 1. Clone and configure

```bash
git clone https://github.com/mamochiro/iic-grapghrag.git
cd iic-grapghrag
cp .env.example .env
```

Open `.env` and fill in at minimum:

```env
NVIDIA_API_KEY=nvapi-...        # from build.nvidia.com → API Keys (embeddings)
GROQ_API_KEY=gsk_...            # from console.groq.com → API Keys (chat/synthesis)
NEO4J_PASSWORD=yourpassword     # pick anything, used internally
```

Everything else is optional for a first run.

### 2. Start the stack

```bash
docker compose up -d
```

This starts two services:
- **neo4j** on ports `7474` (browser) and `7688` (bolt)
- **app** (Streamlit UI) on port `8501`

Wait ~30 seconds for Neo4j to be healthy, then open:

- **UI:** http://localhost:8501
- **Neo4j Browser:** http://localhost:7474 (username: `neo4j`, password: from `.env`)

### 3. Ingest some data

The knowledge graph is empty until you feed it documents. You have several options:

#### Option A — Upload a file in the UI
Open the **"📎 Upload a document"** panel and drop a PDF, DOCX, TXT, or MD file.
Check **"Vector index only"** for a fast first pass (skips LLM extraction).

#### Option B — Ingest URLs from the command line

```bash
# activate your local Python environment first
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest --urls https://example.com/doc1 https://example.com/doc2
```

#### Option C — Obsidian vault
Open the **"🧠 Obsidian vault"** panel, enter the path to your vault, and click **Ingest vault**.
Your `[[wikilinks]]` become graph edges automatically — no LLM needed.

```bash
# or via CLI
python -m src.ingest --obsidian-vault /path/to/your/vault
python -m src.ingest --obsidian-vault /path/to/your/vault --vector-only  # fast path
```

#### Option D — Confluence / GitLab
Set `CONFLUENCE_SPACES` or `GITLAB_PROJECTS` in `.env`, then:

```bash
python -m src.ingest --confluence-spaces ENG DOCS
python -m src.ingest --gitlab-projects group/repo1 group/repo2
```

### 4. Verify the graph

```bash
python -m scripts.smoke_test      # Neo4j ping + agentmemory ping
python -m scripts.inspect_graph   # node counts, top-connected nodes, orphan rate
```

Or open Neo4j Browser at http://localhost:7474 and run:
```cypher
MATCH (n) RETURN labels(n), count(n) ORDER BY count(n) DESC
```

### 5. Ask questions

Open http://localhost:8501 and type your question. The agent will:
1. Search past Q&A memory for relevant prior answers
2. Route to vector, graph, or hybrid retrieval
3. Synthesize an answer with inline `[source]` citations
4. Save the Q&A to memory for future sessions

---

## Project structure

```
iic-graphrag/
├── src/
│   ├── config.py          ← all settings (reads .env)
│   ├── schema.py          ← node labels + relationship types (single source of truth)
│   ├── ingest.py          ← loaders: URL, Confluence, GitLab, Obsidian, file upload
│   ├── prompts.py         ← all LLM prompts in one place
│   ├── agent.py           ← LangGraph StateGraph (the routing + answer logic)
│   ├── memory.py          ← agentmemory client (persistent Q&A recall)
│   ├── ui.py              ← Streamlit web app
│   └── retrievers/
│       ├── vector.py      ← semantic search via Neo4j vector index
│       └── graph.py       ← Cypher generation + execution via GraphCypherQAChain
├── eval/
│   ├── questions.yaml     ← 20 benchmark questions (lookup / relationship / filtering)
│   └── run_eval.py        ← runs questions through retrievers, writes CSV report
├── scripts/
│   ├── smoke_test.py      ← connectivity check (Neo4j + agentmemory)
│   ├── inspect_graph.py   ← graph stats: node counts, top nodes, orphan rate
│   └── reset_graph.py     ← wipe Neo4j clean (destructive — dev only)
├── tests/
│   ├── test_agent.py      ← unit tests for routing + memory nodes (mocked)
│   └── test_retrievers.py ← unit tests for vector + graph retrievers (mocked)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Knowledge graph schema

Every entity you ingest is stored as a node. Relationships between entities are stored as edges.

### Node types

| Label | Example |
|---|---|
| `Paper` | "Attention Is All You Need" |
| `Author` | "Vaswani et al." |
| `Concept` | "self-attention" (also used for Obsidian notes) |
| `Method` | "Transformer architecture" |
| `Dataset` | "WMT-14 EN-DE" |
| `Module` | "torch.nn.Transformer" |

### Relationship types

| Type | Meaning |
|---|---|
| `AUTHORED_BY` | Paper → Author |
| `CITES` | Paper → Paper |
| `USES_METHOD` | Paper → Method |
| `EVALUATES_ON` | Paper → Dataset |
| `IMPORTS` | Module → Module |
| `MENTIONS_CONCEPT` | Paper/Note → Concept |

All node names are **lowercased and stripped** before insert so "Self-Attention" and "self-attention" are the same node.

---

## Running the eval benchmark

```bash
python -m eval.run_eval                          # both retrievers, all 20 questions
python -m eval.run_eval --retrievers vector      # vector only
python -m eval.run_eval --categories lookup      # lookup questions only
python -m eval.run_eval --ids L01 R03 F02        # specific questions
```

Results are written to `eval/results/eval_YYYYMMDD_HHMMSS.csv`.

---

## Running tests

```bash
pytest                              # all tests
pytest tests/test_retrievers.py -v  # retriever tests only
pytest tests/test_agent.py -v       # agent routing tests only
```

Tests are fully mocked — no Neo4j or API keys needed.

---

## Common commands

```bash
# Restart only the app (after code changes)
docker compose up -d --build app

# View app logs
docker compose logs -f app

# View Neo4j logs
docker compose logs -f neo4j

# Reset the graph (wipe all data — dev only)
python -m scripts.reset_graph

# Stop everything
docker compose down
```

---

## How the agent decides which retriever to use

The agent uses a **keyword router** (no LLM call, no API cost) to classify each question, then applies a cascade safety net:

| Signal words in question | Route |
|---|---|
| "how many", "list all", "who authored", "which papers", "cite", "count", "top"… | graph |
| "compare", "vs", "versus", "difference between", "both", "after 20XX"… | hybrid |
| everything else | vector |

**Cascade safety net (vector path only):** if vector returns zero results, graph runs automatically as a fallback. If both return nothing, a fixed response fires without any LLM call.

**Hybrid path** runs both vector and graph concurrently (`asyncio.gather`) and merges the results before synthesis.

---

## Environment variables reference

| Variable | Required | Default | Description |
|---|---|---|---|
| `NVIDIA_API_KEY` | Yes | — | NVIDIA NIM API key (embeddings) |
| `GROQ_API_KEY` | Yes | — | Groq API key (synthesis + extraction) |
| `NEO4J_PASSWORD` | Yes | `password` | Neo4j password |
| `NEO4J_URI` | No | `bolt://localhost:7688` | Neo4j connection URI |
| `NVIDIA_EMBEDDING_MODEL` | No | `nvidia/nv-embedqa-e5-v5` | Embedding model |
| `GROQ_CHAT_MODEL` | No | `llama-3.3-70b-versatile` | Groq chat model |
| `DATA_URLS` | No | — | Comma-separated URLs to ingest on startup |
| `CONFLUENCE_URL` | No | — | Confluence base URL |
| `CONFLUENCE_API_TOKEN` | No | — | Confluence API token |
| `CONFLUENCE_SPACES` | No | — | Comma-separated space keys |
| `GITLAB_URL` | No | `https://gitlab.com` | GitLab base URL |
| `GITLAB_TOKEN` | No | — | GitLab personal access token |
| `GITLAB_PROJECTS` | No | — | Comma-separated project paths |
| `GITLAB_CODE_PATHS` | No | `` (disabled) | Comma-separated path prefixes to fetch code files from (e.g. `modules/,app/api/`) |
| `GITLAB_CODE_EXTENSIONS` | No | `.ts,.tsx,.prisma` | File extensions to include when fetching code |
| `OBSIDIAN_VAULT_PATH` | No | — | Absolute path to Obsidian vault |
| `AGENTMEMORY_URL` | No | `http://localhost:3111` | agentmemory sidecar URL |
| `AGENTMEMORY_SECRET` | No | `changeme` | agentmemory auth secret |
| `UI_PASSWORD` | No | — | Streamlit basic auth password (empty = no auth) |
| `LANGCHAIN_API_KEY` | No | — | LangSmith tracing API key |
| `LANGCHAIN_TRACING_V2` | No | `false` | Enable LangSmith tracing |
