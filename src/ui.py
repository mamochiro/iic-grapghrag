"""Streamlit UI for the IIC GraphRAG agent."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of how streamlit is invoked
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from neo4j import GraphDatabase

from src.agent import RouteEnum, compile_agent
from src.config import get_config
from src.ingest import ingest_file

st.set_page_config(
    page_title="IIC Knowledge Assistant",
    page_icon="🔍",
    layout="wide",
)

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
            if pw == cfg.ui_password:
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

        route: RouteEnum = result["route"]
        answer: str = result["answer"]
        vector_results: list[str] = result["vector_results"]
        graph_results: list[str] = result["graph_results"]
        memory_context: list[str] = result["memory_context"]

        # Persist to history
        st.session_state["history"].insert(0, {
            "question": question.strip(),
            "route": route,
            "answer": answer,
            "vector": vector_results,
            "graph": graph_results,
            "memory": memory_context,
        })
        st.session_state["history"] = st.session_state["history"][:20]

        # Answer card
        route_badge = {
            RouteEnum.vector: "🔵 vector",
            RouteEnum.graph: "🟢 graph",
            RouteEnum.hybrid: "🟣 hybrid",
        }.get(route, str(route))

        st.markdown(f"**Route:** {route_badge}")
        st.markdown("---")
        st.markdown(answer)

        # Trace expander
        with st.expander("🔎 Trace", expanded=False):
            if memory_context:
                st.markdown("**Memory context (from past sessions)**")
                for m in memory_context:
                    st.markdown(f"> {m}")

            if vector_results:
                st.markdown("**Vector retrieval results**")
                for i, r in enumerate(vector_results, 1):
                    st.markdown(f"*[{i}]* {r[:300]}…" if len(r) > 300 else f"*[{i}]* {r}")

            if graph_results:
                st.markdown("**Graph retrieval results**")
                for i, r in enumerate(graph_results, 1):
                    st.markdown(f"*[{i}]* {r[:300]}…" if len(r) > 300 else f"*[{i}]* {r}")

            if not vector_results and not graph_results:
                st.caption("No retrieval results.")

    # Show history inline below form
    if st.session_state["history"]:
        st.markdown("---")
        st.subheader("Recent answers")
        for entry in st.session_state["history"][1:6]:
            with st.expander(f"Q: {entry['question'][:80]}"):
                route_badge = {
                    RouteEnum.vector: "🔵 vector",
                    RouteEnum.graph: "🟢 graph",
                    RouteEnum.hybrid: "🟣 hybrid",
                }.get(entry["route"], str(entry["route"]))
                st.caption(f"Route: {route_badge}")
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
    if uploaded_files:
        if st.button(f"Ingest {len(uploaded_files)} file(s)", use_container_width=True):
            progress = st.progress(0, text="Starting…")
            total = len(uploaded_files)
            for idx, uploaded in enumerate(uploaded_files):
                progress.progress((idx) / total, text=f"Ingesting {uploaded.name} ({idx + 1}/{total})…")
                try:
                    stats = ingest_file(uploaded.read(), uploaded.name)
                    if stats.docs_loaded:
                        st.success(
                            f"✓ {uploaded.name} — {stats.docs_loaded} page(s), "
                            f"{stats.graph_nodes} nodes, {stats.graph_rels} relationships."
                        )
                    else:
                        st.error(f"✗ {uploaded.name} — no content extracted.")
                except Exception as exc:
                    st.error(f"✗ {uploaded.name} — {exc}")
            progress.progress(1.0, text="All files ingested.")

# ---------------------------------------------------------------------------
# Graph explorer
# ---------------------------------------------------------------------------

st.markdown("---")
with st.expander("🗂️ Graph data explorer", expanded=False):
    cfg = get_config()
    if st.button("Refresh graph stats", use_container_width=True):
        try:
            driver = GraphDatabase.driver(
                cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password)
            )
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
            driver.close()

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

    st.caption("For full visual exploration → Neo4j Browser at http://localhost:7474")
