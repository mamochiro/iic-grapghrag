"""Fetch data from URLs, Confluence, or GitLab → Neo4j graph + vector index."""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field

import io
import tempfile

import gitlab
from atlassian import Confluence
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
    WebBaseLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from neo4j import GraphDatabase
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_neo4j import Neo4jGraph, Neo4jVector

from src.config import Config, get_config
from src.schema import NODE_LABELS, RELATIONSHIP_TYPES

logger = logging.getLogger(__name__)


@dataclass
class IngestStats:
    sources_fetched: int = 0
    docs_loaded: int = 0
    graph_nodes: int = 0
    graph_rels: int = 0
    failures: list[str] = field(default_factory=list)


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


def load_gitlab(config: Config) -> list[Document]:
    """Fetch README and wiki content from configured GitLab projects."""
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
            logger.info("GitLab: loaded docs from %s", proj_path)
        except Exception as exc:
            logger.error("GitLab project %s failed: %s", proj_path, exc)
    return docs


# ---------------------------------------------------------------------------
# Uploaded file loader
# ---------------------------------------------------------------------------

def load_uploaded_file(file_bytes: bytes, filename: str) -> list[Document]:
    """Load a user-uploaded file (PDF, DOCX, TXT, MD) into Documents."""
    ext = filename.rsplit(".", 1)[-1].lower()
    source_label = f"upload://{filename}"

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        if ext == "pdf":
            loader = PyPDFLoader(tmp_path)
        elif ext in ("docx", "doc"):
            loader = UnstructuredWordDocumentLoader(tmp_path)
        elif ext in ("txt", "md", "rst"):
            loader = TextLoader(tmp_path, encoding="utf-8")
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
    llm = ChatNVIDIA(
        model=config.nvidia_chat_model,
        api_key=config.nvidia_api_key,
        max_completion_tokens=4096,
    )
    transformer = LLMGraphTransformer(
        llm=llm,
        allowed_nodes=NODE_LABELS,
        allowed_relationships=RELATIONSHIP_TYPES,
        ignore_tool_usage=True,
    )
    graph_docs = []
    for i, doc in enumerate(docs):
        logger.info("Extracting graph from doc %d/%d…", i + 1, len(docs))
        result = _retry_on_rate_limit(transformer.convert_to_graph_documents, [doc])
        graph_docs.extend(result)
    logger.info("Extracted %d graph documents", len(graph_docs))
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


def build_vector_index(docs: list[Document], config: Config) -> Neo4jVector:
    # NVIDIA nv-embedqa-e5-v5 has a 512-token limit — chunk before embedding
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # Deduplicate by content to avoid MERGE conflicts within the same transaction
    seen: set[str] = set()
    unique_chunks = [c for c in chunks if not (c.page_content in seen or seen.add(c.page_content))]  # type: ignore[func-returns-value]
    logger.info("Vector index: %d chunks (%d unique) from %d docs", len(chunks), len(unique_chunks), len(docs))
    chunks = unique_chunks

    # Drop vector index, uniqueness constraint, and all VectorChunk nodes for clean re-ingest
    driver = GraphDatabase.driver(config.neo4j_uri, auth=(config.neo4j_username, config.neo4j_password))
    with driver.session() as session:
        session.run("DROP INDEX doc_vector_index IF EXISTS")
        session.run("MATCH (n:VectorChunk) DETACH DELETE n")
        constraints = session.run(
            "SHOW CONSTRAINTS WHERE labelsOrTypes = ['VectorChunk']"
        ).data()
        for c in constraints:
            session.run(f"DROP CONSTRAINT {c['name']} IF EXISTS")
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

    docs: list[Document] = []
    docs.extend(load_urls(urls))
    docs.extend(load_confluence(cfg))
    docs.extend(load_gitlab(cfg))

    if not docs:
        logger.error("No documents loaded. Set DATA_URLS, CONFLUENCE_SPACES, or GITLAB_PROJECTS.")
        return IngestStats()

    graph_docs = extract_graph(docs, cfg)
    stats = write_to_neo4j(graph_docs, cfg)
    build_vector_index(docs, cfg)

    stats.sources_fetched = len(urls)
    stats.docs_loaded = len(docs)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ingest data into Neo4j knowledge graph")
    parser.add_argument("--urls", nargs="+", help="Web URLs to fetch")
    parser.add_argument("--confluence-spaces", nargs="+", metavar="SPACE", help="Confluence space keys")
    parser.add_argument("--gitlab-projects", nargs="+", metavar="PATH", help="GitLab project paths (group/repo)")
    args = parser.parse_args()

    stats = ingest(
        urls=args.urls,
        confluence_spaces=args.confluence_spaces,
        gitlab_projects=args.gitlab_projects,
    )
    print(
        f"\nIngest complete: {stats.docs_loaded} docs, "
        f"{stats.graph_nodes} nodes, {stats.graph_rels} relationships"
    )


if __name__ == "__main__":
    main()
