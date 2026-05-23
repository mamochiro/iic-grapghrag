"""Fetch data from URLs, Confluence, or GitLab → Neo4j graph + vector index."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import tempfile

import gitlab  # GitLab API client — handles auth and pagination for project READMEs and wikis
from atlassian import Confluence  # Confluence API client — handles auth and page pagination per space
from langchain_community.document_loaders import (
    PyPDFLoader,             # parses PDF pages into Documents (one Document per page)
    TextLoader,              # reads plain .txt / .md / .rst files
    UnstructuredWordDocumentLoader,  # extracts text from .docx/.doc without requiring LibreOffice
    WebBaseLoader,           # fetches and strips HTML from a URL via BeautifulSoup
)
from langchain_text_splitters import RecursiveCharacterTextSplitter  # chunks docs to fit the 512-token NVIDIA embedding limit
from langchain_core.documents import Document
from neo4j import GraphDatabase  # raw Neo4j driver — used for Cypher that LangChain wrappers don't expose (DROP INDEX, DELETE chunks)
from langchain_experimental.graph_transformers import LLMGraphTransformer  # extracts entities + relationships from text, constrained to schema labels via allowed_nodes/allowed_relationships
from langchain_groq import ChatGroq  # drives LLMGraphTransformer — free-tier LLM, sufficient for structured extraction
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings  # nv-embedqa-e5-v5: retrieval-tuned embeddings; batched here to avoid 429 rate limits
from langchain_neo4j import Neo4jGraph, Neo4jVector
# Neo4jGraph: MERGE-based graph writes + refresh_schema() after ingest
# Neo4jVector: writes chunk embeddings into Neo4j so no separate vector DB is needed

from src.config import Config, get_config
from src.schema import NODE_LABELS, RELATIONSHIP_TYPES

logger = logging.getLogger(__name__)


@dataclass
class IngestStats:
    sources_fetched: int = 0
    docs_loaded: int = 0
    graph_nodes: int = 0
    graph_rels: int = 0
    skipped: int = 0
    failures: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Sync state — tracks content hashes + GitLab commit SHAs between runs
# ---------------------------------------------------------------------------

SYNC_STATE_FILE = Path("data/sync_state.json")


def _doc_hash(doc: Document) -> str:
    return hashlib.md5(doc.page_content.encode()).hexdigest()


def _load_sync_state() -> dict:
    if SYNC_STATE_FILE.exists():
        try:
            return json.loads(SYNC_STATE_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_sync_state(state: dict) -> None:
    SYNC_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SYNC_STATE_FILE.write_text(json.dumps(state, indent=2))


def filter_changed_docs(docs: list[Document], state: dict) -> tuple[list[Document], int]:
    """Split docs into (changed, skipped_count) based on stored content hashes."""
    changed: list[Document] = []
    skipped = 0
    for doc in docs:
        src = doc.metadata.get("source_doc", "")
        current_hash = _doc_hash(doc)
        if state.get(src) == current_hash:
            logger.info("Unchanged, skipping: %s", src)
            skipped += 1
        else:
            doc.metadata["_content_hash"] = current_hash
            changed.append(doc)
    return changed, skipped


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_urls(urls: list[str]) -> list[Document]:
    docs: list[Document] = []
    for url in urls:
        try:
            loaded = WebBaseLoader(url).load()
            for doc in loaded:
                doc.metadata["source_doc"] = url
            docs.extend(loaded)
            logger.info("URL: loaded %d chunk(s) from %s", len(loaded), url)
        except Exception as exc:
            logger.error("URL load failed %s: %s", url, exc)
    return docs


def load_confluence(config: Config) -> list[Document]:
    """Fetch all pages from the configured Confluence space keys."""
    if not config.confluence_url or not config.confluence_api_token:
        return []
    spaces = [s.strip() for s in config.confluence_spaces.split(",") if s.strip()]
    if not spaces:
        logger.info("CONFLUENCE_SPACES not set — skipping Confluence")
        return []

    cf = Confluence(
        url=config.confluence_url,
        username=config.confluence_username,
        password=config.confluence_api_token,
        cloud=True,
    )
    docs: list[Document] = []
    for space in spaces:
        try:
            start, limit = 0, 50
            while True:
                pages = cf.get_all_pages_from_space(space, start=start, limit=limit, expand="body.storage")
                if not pages:
                    break
                for page in pages:
                    body = page.get("body", {}).get("storage", {}).get("value", "")
                    url = f"{config.confluence_url}/wiki/spaces/{space}/pages/{page['id']}"
                    docs.append(Document(
                        page_content=body,
                        metadata={"source_doc": url, "title": page.get("title", ""), "space": space},
                    ))
                start += limit
                if len(pages) < limit:
                    break
            logger.info("Confluence: loaded %d pages from space %s", len(docs), space)
        except Exception as exc:
            logger.error("Confluence space %s failed: %s", space, exc)
    return docs


def load_gitlab(config: Config, state: dict | None = None) -> list[Document]:
    """Fetch README and wiki content from configured GitLab projects.

    If `state` is provided, projects whose latest commit SHA matches the stored
    SHA are skipped entirely — no API calls for their file content.
    """
    if not config.gitlab_token:
        return []
    projects = [p.strip() for p in config.gitlab_projects.split(",") if p.strip()]
    if not projects:
        logger.info("GITLAB_PROJECTS not set — skipping GitLab")
        return []

    gl = gitlab.Gitlab(config.gitlab_url, private_token=config.gitlab_token)
    docs: list[Document] = []
    for proj_path in projects:
        try:
            proj = gl.projects.get(proj_path)

            # Commit SHA check — skip project if nothing changed
            if state is not None:
                sha_key = f"_gitlab_sha:{proj_path}"
                recent = proj.commits.list(page=1, per_page=1)
                current_sha = recent[0].id if recent else ""
                if current_sha and state.get(sha_key) == current_sha:
                    logger.info("GitLab: %s unchanged (sha %s…), skipping", proj_path, current_sha[:8])
                    continue
                state[sha_key] = current_sha

            # README
            for readme in ("README.md", "README.rst", "README"):
                try:
                    f = proj.files.get(file_path=readme, ref=proj.default_branch)
                    content = f.decode().decode("utf-8", errors="replace")
                    source = f"{config.gitlab_url}/{proj_path}/-/blob/{proj.default_branch}/{readme}"
                    docs.append(Document(
                        page_content=content,
                        metadata={"source_doc": source, "project": proj_path},
                    ))
                    break
                except Exception:
                    continue

            # Wiki pages
            try:
                for wiki in proj.wikis.list(all=True):
                    source = f"{config.gitlab_url}/{proj_path}/-/wikis/{wiki.slug}"
                    docs.append(Document(
                        page_content=wiki.content or "",
                        metadata={"source_doc": source, "project": proj_path},
                    ))
            except Exception:
                pass
            # Code files — only if GITLAB_CODE_PATHS is configured
            code_docs = _load_gitlab_code_files(proj, config)
            docs.extend(code_docs)

            logger.info("GitLab: loaded docs from %s (%d code files)", proj_path, len(code_docs))
        except Exception as exc:
            logger.error("GitLab project %s failed: %s", proj_path, exc)
    return docs


def _load_gitlab_code_files(proj, config: Config) -> list[Document]:
    """Fetch source code files from a GitLab project filtered by path prefix and extension."""
    path_prefixes = [p.strip() for p in config.gitlab_code_paths.split(",") if p.strip()]
    extensions = {e.strip().lower() for e in config.gitlab_code_extensions.split(",") if e.strip()}

    if not path_prefixes or not extensions:
        return []

    MAX_CODE_FILES = 200
    docs: list[Document] = []
    branch = proj.default_branch

    for prefix in path_prefixes:
        try:
            items = proj.repository_tree(path=prefix, ref=branch, recursive=True, all=True)
        except Exception as exc:
            logger.warning("GitLab: could not list %s in %s: %s", prefix, proj.path_with_namespace, exc)
            continue

        for item in items:
            if item["type"] != "blob":
                continue
            file_path = item["path"]
            ext = "." + file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
            if ext not in extensions:
                continue
            # Skip generated / test files
            if any(skip in file_path for skip in ("node_modules", ".next", "dist", ".spec.", ".test.", "__snapshots__")):
                continue
            try:
                f = proj.files.get(file_path=file_path, ref=branch)
                content = f.decode().decode("utf-8", errors="replace")
                if not content.strip():
                    continue
                source = f"{config.gitlab_url}/{proj.path_with_namespace}/-/blob/{branch}/{file_path}"
                docs.append(Document(
                    page_content=content,
                    metadata={"source_doc": source, "project": proj.path_with_namespace, "file_path": file_path},
                ))
                logger.info("GitLab code: fetched %s", file_path)
                if len(docs) >= MAX_CODE_FILES:
                    logger.warning("GitLab code: file limit reached (%d), stopping", MAX_CODE_FILES)
                    return docs
            except Exception as exc:
                logger.warning("GitLab: could not fetch %s: %s", file_path, exc)

    return docs


# ---------------------------------------------------------------------------
# Obsidian vault loader
# ---------------------------------------------------------------------------

_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")


def load_obsidian(vault_path: str) -> list[Document]:
    """Walk an Obsidian vault and return one Document per .md file.

    Wikilinks ([[Note Name]]) are stored in metadata["wikilinks"] so they can
    be written as graph edges without an LLM call.
    """
    root = Path(vault_path)
    if not root.is_dir():
        logger.error("Obsidian vault path not found: %s", vault_path)
        return []

    docs: list[Document] = []
    for md_file in sorted(root.rglob("*.md")):
        try:
            content = md_file.read_text(encoding="utf-8", errors="replace")
            wikilinks = [m.group(1).strip() for m in _WIKILINK_RE.finditer(content)]
            docs.append(Document(
                page_content=content,
                metadata={
                    "source_doc": str(md_file),
                    "title": md_file.stem,
                    "wikilinks": wikilinks,
                },
            ))
        except Exception as exc:
            logger.error("Obsidian: failed to load %s: %s", md_file, exc)

    logger.info("Obsidian: loaded %d notes from %s", len(docs), vault_path)
    return docs


def write_obsidian_links_to_neo4j(docs: list[Document], config: Config) -> IngestStats:
    """Write Obsidian notes as Concept nodes + wikilink MENTIONS_CONCEPT edges.

    This is the fast path — no LLM calls. Wikilinks in the markdown become
    directed edges in the graph, preserving the user's intentional structure.
    """
    stats = IngestStats()
    driver = GraphDatabase.driver(config.neo4j_uri, auth=(config.neo4j_username, config.neo4j_password))

    with driver.session() as session:
        for doc in docs:
            title = doc.metadata.get("title", "").lower().strip()
            source = doc.metadata.get("source_doc", "")
            wikilinks: list[str] = doc.metadata.get("wikilinks", [])

            session.run(
                """
                MERGE (c:Concept {id: $id})
                SET c.source_doc = $source, c.title = $title
                """,
                id=title, source=source, title=title,
            )
            stats.graph_nodes += 1

            for link in wikilinks:
                link_id = link.lower().strip()
                session.run(
                    """
                    MERGE (t:Concept {id: $target_id})
                    WITH t
                    MATCH (s:Concept {id: $source_id})
                    MERGE (s)-[r:MENTIONS_CONCEPT]->(t)
                    SET r.confidence = 1.0, r.evidence_chunk_id = $source_id
                    """,
                    target_id=link_id, source_id=title,
                )
                stats.graph_rels += 1

    driver.close()

    graph = Neo4jGraph(url=config.neo4j_uri, username=config.neo4j_username, password=config.neo4j_password)
    graph.refresh_schema()

    logger.info("Obsidian: %d concept nodes, %d wikilink edges", stats.graph_nodes, stats.graph_rels)
    return stats


def ingest_obsidian(vault_path: str, vector_only: bool = False, config: Config | None = None) -> IngestStats:
    """Load an Obsidian vault and ingest into Neo4j + vector index."""
    cfg = config or get_config()
    docs = load_obsidian(vault_path)
    if not docs:
        return IngestStats()

    if vector_only:
        build_vector_index(docs, cfg)
        return IngestStats(sources_fetched=1, docs_loaded=len(docs))

    stats = write_obsidian_links_to_neo4j(docs, cfg)
    build_vector_index(docs, cfg)
    stats.sources_fetched = 1
    stats.docs_loaded = len(docs)
    return stats


# ---------------------------------------------------------------------------
# Uploaded file loader
# ---------------------------------------------------------------------------

def load_uploaded_file(file_bytes: bytes, filename: str) -> list[Document]:
    """Load a user-uploaded file (PDF, DOCX, TXT, MD) into Documents."""
    ext = filename.rsplit(".", 1)[-1].lower()
    source_label = f"upload://{filename}"

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)
    try:
        if ext == "pdf":
            loader = PyPDFLoader(str(tmp_path))
        elif ext in ("docx", "doc"):
            loader = UnstructuredWordDocumentLoader(str(tmp_path))
        elif ext in ("txt", "md", "rst"):
            loader = TextLoader(str(tmp_path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: .{ext}")

        docs = loader.load()
        for doc in docs:
            doc.metadata["source_doc"] = source_label
        logger.info("Uploaded file: loaded %d page(s) from %s", len(docs), filename)
        return docs
    except Exception as exc:
        logger.error("Failed to load uploaded file %s: %s", filename, exc)
        return []
    finally:
        tmp_path.unlink(missing_ok=True)


def ingest_file(file_bytes: bytes, filename: str, config: Config | None = None) -> IngestStats:
    """Ingest a single uploaded file into the knowledge graph."""
    cfg = config or get_config()
    docs = load_uploaded_file(file_bytes, filename)
    if not docs:
        return IngestStats()
    graph_docs = extract_graph(docs, cfg)
    stats = write_to_neo4j(graph_docs, cfg)
    build_vector_index(docs, cfg)
    stats.docs_loaded = len(docs)
    stats.sources_fetched = 1
    return stats


# ---------------------------------------------------------------------------
# Graph extraction + storage
# ---------------------------------------------------------------------------

# Disk cache for graph-extraction results — keyed by chunk content hash.
# Re-running ingest after a crash skips already-processed chunks.
_EXTRACT_CACHE_DIR = Path("data/extract_cache")
_WORD_RX = re.compile(r"[A-Za-z฀-๿]{3,}")

# Groq free tier = 30 RPM. Throttle to ~25 RPM to leave headroom and avoid 429s.
_MIN_INTERVAL_SEC = 2.4
_last_call_ts = 0.0


def _throttle() -> None:
    """Block until at least _MIN_INTERVAL_SEC has passed since the last LLM call."""
    global _last_call_ts
    now = time.monotonic()
    wait = _MIN_INTERVAL_SEC - (now - _last_call_ts)
    if wait > 0:
        time.sleep(wait)
    _last_call_ts = time.monotonic()


def _is_worth_extracting(text: str) -> bool:
    """Skip boilerplate / TOC / repetitive chunks that yield no useful entities."""
    words = _WORD_RX.findall(text)
    if len(words) < 20:
        return False
    if len(set(words)) / len(words) < 0.3:   # >70% repeated tokens
        return False
    return True


def _extract_cache_path(text: str) -> Path:
    return _EXTRACT_CACHE_DIR / f"{hashlib.sha256(text.encode()).hexdigest()}.pkl"


def _extract_cache_get(text: str):
    p = _extract_cache_path(text)
    if not p.exists():
        return None
    try:
        return pickle.loads(p.read_bytes())
    except Exception as exc:
        logger.warning("Corrupt cache entry %s: %s", p.name, exc)
        return None


def _extract_cache_put(text: str, result) -> None:
    _EXTRACT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _extract_cache_path(text).write_bytes(pickle.dumps(result))


def _retry_on_rate_limit(fn, *args, max_attempts: int = 5, **kwargs):
    """Call fn(*args, **kwargs) retrying on 429 with exponential backoff."""
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if ("429" in str(exc) or "Too Many Requests" in str(exc)) and attempt < max_attempts - 1:
                wait = 2 ** (attempt + 2)   # 4 → 8 → 16 → 32 seconds
                logger.warning("Rate limited (attempt %d/%d) — waiting %ds…", attempt + 1, max_attempts, wait)
                time.sleep(wait)
            else:
                raise


def extract_graph(docs: list[Document], config: Config) -> list:
    # Use the smaller/faster 8B model for extraction — structured entity
    # extraction doesn't need 70B quality, and the 8B has ~2.5× the free-tier
    # TPM budget (30k vs 12k) and ~5× lower latency.
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=config.groq_api_key,
        max_tokens=2048,
    )
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=NODE_LABELS,
        allowed_relationships=RELATIONSHIP_TYPES,
        ignore_tool_usage=True,
        additional_instructions="""
Label mapping guide:
- Module: software components, services, features, or code modules (e.g. auth service, portfolio module, transaction processing, API client, dashboard component). NOT generic tech libraries like React or TypeScript.
- Concept: abstract ideas, features, or capabilities (e.g. OTP verification, role-based access, fund tracking).
- Method: algorithms, patterns, or technical approaches (e.g. HNSW indexing, MERGE-based deduplication).
- Paper: documents, READMEs, specs, or technical write-ups.
- Author: people, teams, or organisations that created or own something.
- Dataset: databases, data sources, schemas, or collections of records.
When in doubt about a software component vs a library — if it is a feature of THIS project, use Module. If it is a third-party dependency, use Concept.
""",
    )
    # Groq free tier caps requests at 12k tokens. Chunk to ~3k chars (~750 tokens)
    # so even with the system prompt overhead each request stays well under the limit.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""]
    )
    graph_docs = []
    stats = {"cached": 0, "extracted": 0, "skipped_filter": 0, "skipped_error": 0}
    for i, doc in enumerate(docs):
        chunks = splitter.split_documents([doc])
        logger.info(
            "Extracting graph from doc %d/%d (%d chunk(s))…",
            i + 1, len(docs), len(chunks),
        )
        for j, chunk in enumerate(chunks):
            text = chunk.page_content
            if not _is_worth_extracting(text):
                stats["skipped_filter"] += 1
                continue
            cached = _extract_cache_get(text)
            if cached is not None:
                graph_docs.extend(cached)
                stats["cached"] += 1
                continue
            try:
                _throttle()
                result = _retry_on_rate_limit(
                    transformer.convert_to_graph_documents, [chunk]
                )
                _extract_cache_put(text, result)
                graph_docs.extend(result)
                stats["extracted"] += 1
            except Exception as exc:
                stats["skipped_error"] += 1
                logger.warning(
                    "Skipped chunk %d/%d of doc %d: %s",
                    j + 1, len(chunks), i + 1, exc,
                )
    logger.info(
        "Extraction: %d cached, %d new, %d filtered, %d errors → %d graph documents",
        stats["cached"], stats["extracted"], stats["skipped_filter"],
        stats["skipped_error"], len(graph_docs),
    )
    return graph_docs


def write_to_neo4j(graph_docs: list, config: Config) -> IngestStats:
    stats = IngestStats()
    graph = Neo4jGraph(
        url=config.neo4j_uri,
        username=config.neo4j_username,
        password=config.neo4j_password,
    )
    for gdoc in graph_docs:
        for node in gdoc.nodes:
            node.id = node.id.lower().strip()
        for rel in gdoc.relationships:
            rel.source.id = rel.source.id.lower().strip()
            rel.target.id = rel.target.id.lower().strip()

    graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=False)
    graph.refresh_schema()

    for gdoc in graph_docs:
        stats.graph_nodes += len(gdoc.nodes)
        stats.graph_rels += len(gdoc.relationships)

    logger.info("Neo4j: %d nodes, %d relationships", stats.graph_nodes, stats.graph_rels)
    return stats


def build_vector_index(docs: list[Document], config: Config, full_rebuild: bool = False) -> Neo4jVector:
    # NVIDIA nv-embedqa-e5-v5 has a 512-token limit — chunk before embedding
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # Deduplicate by content to avoid MERGE conflicts within the same transaction
    seen: set[str] = set()
    unique_chunks: list[Document] = []
    for c in chunks:
        if c.page_content not in seen:
            seen.add(c.page_content)
            unique_chunks.append(c)
    logger.info("Vector index: %d chunks (%d unique) from %d docs", len(chunks), len(unique_chunks), len(docs))
    chunks = unique_chunks

    driver = GraphDatabase.driver(config.neo4j_uri, auth=(config.neo4j_username, config.neo4j_password))
    with driver.session() as session:
        if full_rebuild:
            # Wipe everything — used only when explicitly requested
            session.run("DROP INDEX doc_vector_index IF EXISTS")
            session.run("MATCH (n:VectorChunk) DETACH DELETE n")
            constraints = session.run(
                "SHOW CONSTRAINTS WHERE labelsOrTypes = ['VectorChunk']"
            ).data()
            for c in constraints:
                session.run(f"DROP CONSTRAINT {c['name']} IF EXISTS")
        else:
            # Incremental: delete only chunks belonging to the sources being re-synced
            sources = list({c.metadata.get("source_doc", "") for c in chunks})
            session.run(
                "MATCH (n:VectorChunk) WHERE n.source_doc IN $sources DETACH DELETE n",
                sources=sources,
            )
            logger.info("Vector index: removed old chunks for %d source(s)", len(sources))
    driver.close()

    embeddings = NVIDIAEmbeddings(
        model=config.nvidia_embedding_model,
        api_key=config.nvidia_api_key,
    )

    # Embed in small batches to avoid 429 rate limits
    batch_size = 10
    texts = [c.page_content for c in chunks]
    all_vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        logger.info("Embedding batch %d–%d of %d…", i + 1, i + len(batch), len(texts))
        vecs = _retry_on_rate_limit(embeddings.embed_documents, batch)
        all_vectors.extend(vecs)
        if i + batch_size < len(texts):
            time.sleep(1)   # small pause between batches

    text_embeddings = list(zip(texts, all_vectors))
    metadatas = [c.metadata for c in chunks]

    store = Neo4jVector.from_embeddings(
        text_embeddings,
        embeddings,
        metadatas=metadatas,
        url=config.neo4j_uri,
        username=config.neo4j_username,
        password=config.neo4j_password,
        index_name="doc_vector_index",
        node_label="VectorChunk",
        text_node_property="text",
        embedding_node_property="embedding",
    )
    logger.info("Vector index: indexed %d chunks", len(chunks))
    return store


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def ingest(
    urls: list[str] | None = None,
    confluence_spaces: list[str] | None = None,
    gitlab_projects: list[str] | None = None,
    config: Config | None = None,
    force: bool = False,
    vector_only: bool = False,
) -> IngestStats:
    cfg = config or get_config()

    # URL override from args; fall back to .env
    if urls is None:
        raw = cfg.data_urls.strip()
        urls = [u.strip() for u in raw.split(",") if u.strip()] if raw else []

    # Space/project overrides from args; fall back to .env
    if confluence_spaces is not None:
        cfg = cfg.model_copy(update={"confluence_spaces": ",".join(confluence_spaces)})
    if gitlab_projects is not None:
        cfg = cfg.model_copy(update={"gitlab_projects": ",".join(gitlab_projects)})

    state = _load_sync_state()

    all_docs: list[Document] = []
    all_docs.extend(load_urls(urls))
    all_docs.extend(load_confluence(cfg))
    all_docs.extend(load_gitlab(cfg, state=state))   # SHA check happens here

    if not all_docs:
        logger.error("No documents loaded. Set DATA_URLS, CONFLUENCE_SPACES, or GITLAB_PROJECTS.")
        return IngestStats()

    if force:
        docs, skipped = all_docs, 0
    else:
        docs, skipped = filter_changed_docs(all_docs, state)

    if not docs:
        logger.info("All %d doc(s) unchanged — nothing to do.", skipped)
        return IngestStats(skipped=skipped)

    logger.info("%d doc(s) changed, %d unchanged — processing changed only.", len(docs), skipped)

    if vector_only:
        build_vector_index(docs, cfg, full_rebuild=force)
        stats = IngestStats(sources_fetched=len(docs), docs_loaded=len(docs), skipped=skipped)
    else:
        graph_docs = extract_graph(docs, cfg)
        stats = write_to_neo4j(graph_docs, cfg)
        build_vector_index(docs, cfg, full_rebuild=force)

    # Persist updated hashes so next run can skip unchanged docs
    for doc in docs:
        src = doc.metadata.get("source_doc", "")
        state[src] = doc.metadata.get("_content_hash", _doc_hash(doc))
    _save_sync_state(state)

    stats.sources_fetched = len(urls)
    stats.docs_loaded = len(docs)
    stats.skipped = skipped
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ingest data into Neo4j knowledge graph")
    parser.add_argument("--urls", nargs="+", help="Web URLs to fetch")
    parser.add_argument("--confluence-spaces", nargs="+", metavar="SPACE", help="Confluence space keys")
    parser.add_argument("--gitlab-projects", nargs="+", metavar="PATH", help="GitLab project paths (group/repo)")
    parser.add_argument("--obsidian-vault", metavar="PATH", help="Absolute path to Obsidian vault directory")
    parser.add_argument("--vector-only", action="store_true", help="Skip graph extraction (faster, vector index only)")
    parser.add_argument("--force", action="store_true", help="Re-process all docs even if unchanged")
    args = parser.parse_args()

    if args.obsidian_vault:
        stats = ingest_obsidian(args.obsidian_vault, vector_only=args.vector_only)
    else:
        stats = ingest(
            urls=args.urls,
            confluence_spaces=args.confluence_spaces,
            gitlab_projects=args.gitlab_projects,
            force=args.force,
            vector_only=args.vector_only,
        )
    logger.info(
        "Ingest complete: %d docs, %d nodes, %d relationships",
        stats.docs_loaded, stats.graph_nodes, stats.graph_rels,
    )


if __name__ == "__main__":
    main()
