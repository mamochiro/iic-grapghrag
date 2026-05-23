"""Streamlit UI for the IIC GraphRAG agent."""
from __future__ import annotations

import asyncio
import hmac
import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of how streamlit is invoked
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from neo4j import GraphDatabase

from src.agent import RetrieverPath, compile_agent
from src.config import get_config
from src.ingest import build_vector_index, ingest_file, ingest_obsidian, load_uploaded_file

st.set_page_config(
    page_title="IIC Knowledge Assistant",
    page_icon="🔍",
    layout="wide",
)

_PATH_BADGE = {
    RetrieverPath.vector: "🔵 vector",
    RetrieverPath.graph: "🟢 graph",
    RetrieverPath.hybrid: "🟣 hybrid",
    RetrieverPath.no_data: "⚪ no data",
}

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

_CODE_EXT_LANG = {
    "py": "python", "ts": "typescript", "tsx": "tsx", "js": "javascript",
    "jsx": "jsx", "go": "go", "rs": "rust", "java": "java", "kt": "kotlin",
    "rb": "ruby", "php": "php", "cs": "csharp", "cpp": "cpp", "cc": "cpp",
    "c": "c", "h": "c", "hpp": "cpp", "swift": "swift", "scala": "scala",
    "sh": "bash", "bash": "bash", "zsh": "bash", "yaml": "yaml", "yml": "yaml",
    "json": "json", "toml": "toml", "sql": "sql", "html": "html", "css": "css",
    "vue": "html", "dockerfile": "dockerfile",
}


def _detect_language(source: str) -> str | None:
    """Return a syntax-highlighting language name if the source looks like code."""
    if not source or source == "unknown":
        return None
    name = source.rsplit("/", 1)[-1].lower()
    if name == "dockerfile" or name.endswith(".dockerfile"):
        return "dockerfile"
    if "." in name:
        ext = name.rsplit(".", 1)[-1]
        return _CODE_EXT_LANG.get(ext)
    return None


def _split_source_and_body(chunk: str) -> tuple[str, str]:
    """Parse '[source]\\nbody' format. Returns ('', chunk) if no header."""
    if chunk.startswith("[") and "]\n" in chunk:
        idx = chunk.index("]\n")
        return chunk[1:idx], chunk[idx + 2 :]
    return "", chunk


def _render_chunk(idx: int, chunk: str, max_chars: int = 1200) -> None:
    """Render one retrieved chunk — st.code() for code, markdown otherwise."""
    source, body = _split_source_and_body(chunk)
    lang = _detect_language(source)
    truncated = body[:max_chars]
    suffix = "…" if len(body) > max_chars else ""
    label = f"**[{idx}]** `{source}`" if source else f"**[{idx}]**"
    st.markdown(label)
    if lang:
        st.code(truncated + suffix, language=lang)
    else:
        st.markdown(truncated + suffix)

# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def _check_auth() -> bool:
    cfg = get_config()
    if not cfg.ui_password:
        return True
    if st.session_state.get("authenticated"):
        return True
    with st.container():
        st.title("🔒 IIC Knowledge Assistant")
        pw = st.text_input("Password", type="password", key="pw_input")
        if st.button("Sign in"):
            if hmac.compare_digest(pw, cfg.ui_password):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    return False


if not _check_auth():
    st.stop()

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "agent" not in st.session_state:
    with st.spinner("Loading agent…"):
        st.session_state["agent"] = compile_agent()

if "history" not in st.session_state:
    st.session_state["history"] = []   # list of {question, route, answer, vector, graph}

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

st.title("🔍 IIC Knowledge Assistant")
st.caption("Ask questions about IIC projects — powered by Neo4j GraphRAG + NVIDIA NIM")

col_main, col_history = st.columns([3, 1])

with col_main:
    with st.form("question_form", clear_on_submit=True):
        question = st.text_area(
            "Ask a question",
            placeholder="e.g. What tech stack does IIC Dashboard use?",
            height=80,
        )
        submitted = st.form_submit_button("Ask", use_container_width=True)

    if submitted and question.strip():
        with st.spinner("Thinking…"):
            result = asyncio.run(
                st.session_state["agent"].ainvoke({"question": question.strip()})
            )

        path: RetrieverPath | None = result.get("retriever_path")
        answer: str = result.get("answer", "")
        route_reason: str = result.get("route_reason", "")
        rerank_scores: list[dict] = result.get("rerank_scores", [])
        vector_results: list[str] = result.get("vector_results", [])
        graph_results: list[str] = result.get("graph_results", [])
        memory_context: list[str] = result.get("memory_context", [])

        # Persist to history
        st.session_state["history"].insert(0, {
            "question": question.strip(),
            "path": path,
            "answer": answer,
            "route_reason": route_reason,
            "rerank_scores": rerank_scores,
            "vector": vector_results,
            "graph": graph_results,
            "memory": memory_context,
        })
        st.session_state["history"] = st.session_state["history"][:20]

        route_badge = _PATH_BADGE.get(path, "—")

        st.markdown(f"**Route:** {route_badge}  \n**Why:** {route_reason}")
        st.markdown("---")
        st.markdown(answer)

        # Trace expander
        with st.expander("🔎 Why this result?", expanded=False):
            st.markdown("### Routing decision")
            st.info(route_reason or "—")

            if rerank_scores:
                st.markdown("### Re-ranking scores")
                st.caption("Cross-encoder relevance score for each retrieved chunk (higher = more relevant).")
                for s in rerank_scores:
                    score_str = f"{s['score']:.3f}" if s.get("score") is not None else "n/a (model unavailable)"
                    with st.container(border=True):
                        col_a, col_b = st.columns([1, 5])
                        with col_a:
                            st.metric(label=f"#{s['rank']} score", value=score_str)
                        with col_b:
                            st.caption(f"**Source:** `{s['source']}`")
                            preview = s.get("preview", "")[:300]
                            lang = _detect_language(s.get("source", ""))
                            if lang:
                                st.code(preview, language=lang)
                            else:
                                st.markdown(preview)

            if memory_context:
                st.markdown("### Memory context (past sessions)")
                for m in memory_context:
                    st.markdown(f"> {m}")

            if vector_results:
                st.markdown("### Vector retrieval results")
                for i, r in enumerate(vector_results, 1):
                    _render_chunk(i, r)

            if graph_results:
                st.markdown("### Graph retrieval results")
                st.caption(
                    "Tip: copy any entity name below into the **Entity explorer** "
                    "at the bottom of the page to see its connections."
                )
                for i, r in enumerate(graph_results, 1):
                    _render_chunk(i, r)

            if not vector_results and not graph_results:
                st.caption("No retrieval results.")

    # Show history inline below form
    if st.session_state["history"]:
        st.markdown("---")
        st.subheader("Recent answers")
        for entry in st.session_state["history"][1:6]:
            with st.expander(f"Q: {entry['question'][:80]}"):
                st.caption(f"Route: {_PATH_BADGE.get(entry.get('path'), '—')}")
                st.markdown(entry["answer"])

with col_history:
    st.subheader("Questions")
    if not st.session_state["history"]:
        st.caption("No questions yet.")
    for i, entry in enumerate(st.session_state["history"]):
        if st.button(
            entry["question"][:50] + ("…" if len(entry["question"]) > 50 else ""),
            key=f"hist_{i}",
            use_container_width=True,
        ):
            st.session_state["selected"] = entry

# ---------------------------------------------------------------------------
# Upload panel
# ---------------------------------------------------------------------------

st.markdown("---")
with st.expander("📎 Upload a document to the knowledge base", expanded=False):
    uploaded_files = st.file_uploader(
        "PDF, DOCX, TXT, or MD",
        type=["pdf", "docx", "doc", "txt", "md", "rst"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    vector_only = st.checkbox(
        "Vector index only (skip graph extraction — much faster)",
        value=False,
        help="Builds the semantic search index only. Graph relationships won't be extracted. Good for large files or a quick first pass.",
    )
    if uploaded_files:
        if st.button(f"Ingest {len(uploaded_files)} file(s)", use_container_width=True):
            total = len(uploaded_files)
            for idx, uploaded in enumerate(uploaded_files):
                st.markdown(f"**[{idx + 1}/{total}] {uploaded.name}**")
                status = st.status(f"Processing {uploaded.name}…", expanded=True)
                try:
                    file_bytes = uploaded.read()
                    if len(file_bytes) > _MAX_UPLOAD_BYTES:
                        status.update(label=f"✗ {uploaded.name} — file too large (max 50 MB)", state="error")
                        st.error(f"✗ {uploaded.name} exceeds the 50 MB limit.")
                        continue
                    with status:
                        if vector_only:
                            st.write("📄 Loading document…")
                            docs = load_uploaded_file(file_bytes, uploaded.name)
                            if not docs:
                                st.error("No content extracted.")
                                status.update(label=f"✗ {uploaded.name} — empty", state="error")
                                continue
                            st.write(f"🔢 Embedding {len(docs)} page(s) into vector index…")
                            build_vector_index(docs, get_config())
                            status.update(label=f"✓ {uploaded.name} — vector index built ({len(docs)} page(s))", state="complete")
                            st.success(f"✓ {uploaded.name} — {len(docs)} page(s) indexed (vector only).")
                        else:
                            st.write("📄 Loading document…")
                            st.write("🧠 Extracting graph entities (LLM) — this takes a while for large files…")
                            st.write("🔢 Building vector index…")
                            stats = ingest_file(file_bytes, uploaded.name)
                            if stats.docs_loaded:
                                status.update(
                                    label=f"✓ {uploaded.name} — {stats.docs_loaded} page(s), {stats.graph_nodes} nodes, {stats.graph_rels} rels",
                                    state="complete",
                                )
                                st.success(
                                    f"✓ {uploaded.name} — {stats.docs_loaded} page(s), "
                                    f"{stats.graph_nodes} nodes, {stats.graph_rels} relationships."
                                )
                            else:
                                status.update(label=f"✗ {uploaded.name} — no content extracted", state="error")
                                st.error(f"✗ {uploaded.name} — no content extracted.")
                except Exception as exc:
                    status.update(label=f"✗ {uploaded.name} — error", state="error")
                    st.error(f"✗ {uploaded.name} — {exc}")

# ---------------------------------------------------------------------------
# Obsidian vault
# ---------------------------------------------------------------------------

st.markdown("---")
with st.expander("🧠 Obsidian vault", expanded=False):
    cfg = get_config()
    vault_path = st.text_input(
        "Vault path (absolute path accessible to this server)",
        value=cfg.obsidian_vault_path or "",
        placeholder="/Users/you/Documents/MyVault",
    )
    vector_only_obs = st.checkbox(
        "Vector index only — skip graph extraction (much faster)",
        value=True,
        key="obs_vector_only",
        help="Wikilinks won't be written as graph edges. Good for a quick first pass.",
    )
    if vault_path:
        if st.button("Ingest vault", use_container_width=True):
            status = st.status("Ingesting Obsidian vault…", expanded=True)
            try:
                with status:
                    if vector_only_obs:
                        st.write("📄 Loading notes…")
                        st.write("🔢 Building vector index…")
                    else:
                        st.write("📄 Loading notes…")
                        st.write("🔗 Writing wikilink edges to Neo4j…")
                        st.write("🔢 Building vector index…")
                    stats = ingest_obsidian(vault_path, vector_only=vector_only_obs)
                if stats.docs_loaded:
                    status.update(
                        label=f"✓ {stats.docs_loaded} notes ingested"
                        + (f", {stats.graph_nodes} concept nodes, {stats.graph_rels} wikilink edges" if not vector_only_obs else " (vector only)"),
                        state="complete",
                    )
                    st.success(
                        f"✓ {stats.docs_loaded} notes from `{vault_path}`"
                        + (f" — {stats.graph_nodes} concept nodes, {stats.graph_rels} wikilink edges" if not vector_only_obs else " (vector index only)")
                    )
                else:
                    status.update(label="✗ No notes found", state="error")
                    st.error(f"No .md files found at `{vault_path}`.")
            except Exception as exc:
                status.update(label="✗ Error", state="error")
                st.error(f"Vault ingest failed: {exc}")
    else:
        st.caption("Set `OBSIDIAN_VAULT_PATH` in `.env` to pre-fill, or enter the path above.")

# ---------------------------------------------------------------------------
# Graph explorer
# ---------------------------------------------------------------------------

st.markdown("---")
with st.expander("🗂️ Graph data explorer", expanded=False):
    cfg = get_config()
    if st.button("Refresh graph stats", use_container_width=True):
        try:
            with GraphDatabase.driver(
                cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password)
            ) as driver:
              with driver.session() as session:
                label_counts = session.run(
                    "CALL apoc.meta.stats() YIELD labels RETURN labels"
                ).single()
                rel_counts = session.run(
                    "CALL apoc.meta.stats() YIELD relTypesCount RETURN relTypesCount"
                ).single()
                top_nodes = session.run(
                    "MATCH (n) WHERE n.id IS NOT NULL "
                    "RETURN n.id AS name, labels(n)[0] AS label, "
                    "size([(n)-[]-() | 1]) AS degree "
                    "ORDER BY degree DESC LIMIT 15"
                ).data()

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Node counts by label**")
                if label_counts:
                    for label, count in sorted(label_counts["labels"].items(), key=lambda x: -x[1]):
                        if not label.startswith("_"):
                            st.write(f"- **{label}**: {count}")
            with col_b:
                st.markdown("**Relationship counts by type**")
                if rel_counts:
                    for rel_type, count in sorted(rel_counts["relTypesCount"].items(), key=lambda x: -x[1]):
                        st.write(f"- **{rel_type}**: {count}")

            if top_nodes:
                st.markdown("**Top 15 most-connected nodes**")
                st.dataframe(
                    top_nodes,
                    column_config={
                        "name": "Entity",
                        "label": "Type",
                        "degree": st.column_config.NumberColumn("Connections"),
                    },
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as exc:
            st.error(f"Could not connect to Neo4j: {exc}")

    # ─── Entity explorer ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**🔭 Entity explorer** — pick a node, see its 1-hop neighborhood")

    entity_input = st.text_input(
        "Entity name (lowercase, e.g. 'otp verification')",
        key="entity_input",
        placeholder="otp verification",
    )
    max_neighbors = st.slider("Max neighbors to show", 5, 50, 20, key="max_nb")

    if entity_input.strip():
        try:
            with GraphDatabase.driver(
                cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password)
            ) as driver:
                with driver.session() as session:
                    rows = session.run(
                        """
                        MATCH (n {id: $id})-[r]-(m)
                        RETURN n.id AS src, labels(n)[0] AS src_label,
                               type(r) AS rel,
                               m.id AS dst, labels(m)[0] AS dst_label,
                               startNode(r).id = $id AS outgoing
                        LIMIT $limit
                        """,
                        id=entity_input.strip().lower(),
                        limit=max_neighbors,
                    ).data()

            if not rows:
                st.warning(
                    f"No node found with id `{entity_input.strip().lower()}`. "
                    "Try one of the top-connected nodes above."
                )
            else:
                # Build a Graphviz diagram
                lines = [
                    "digraph G {",
                    "  rankdir=LR;",
                    "  node [shape=box, style=rounded, fontname=Helvetica, fontsize=10];",
                    "  edge [fontname=Helvetica, fontsize=8];",
                ]
                seen = set()

                def _node_id(name: str) -> str:
                    return '"' + name.replace('"', '\\"') + '"'

                center = entity_input.strip().lower()
                lines.append(
                    f"  {_node_id(center)} [style=\"rounded,filled\", fillcolor=\"#cfe2ff\"];"
                )
                seen.add(center)

                for r in rows:
                    other = r["dst"]
                    if other not in seen:
                        lines.append(f"  {_node_id(other)};")
                        seen.add(other)
                    if r["outgoing"]:
                        lines.append(
                            f"  {_node_id(center)} -> {_node_id(other)} "
                            f"[label=\"{r['rel']}\"];"
                        )
                    else:
                        lines.append(
                            f"  {_node_id(other)} -> {_node_id(center)} "
                            f"[label=\"{r['rel']}\"];"
                        )
                lines.append("}")

                st.graphviz_chart("\n".join(lines), use_container_width=True)

                with st.expander(f"Relationships ({len(rows)})", expanded=False):
                    st.dataframe(
                        [
                            {
                                "direction": "→" if r["outgoing"] else "←",
                                "relation": r["rel"],
                                "neighbor": r["dst"],
                                "type": r["dst_label"],
                            }
                            for r in rows
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
        except Exception as exc:
            st.error(f"Could not query Neo4j: {exc}")

    st.caption("For full visual exploration → Neo4j Browser at http://localhost:7474")
