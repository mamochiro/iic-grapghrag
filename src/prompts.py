from __future__ import annotations

from langchain_core.prompts import PromptTemplate

ROUTER_PROMPT = """\
You are a routing agent for a technical documentation system.

Classify the user question into one of three retrieval strategies:
- "vector": factual questions best answered by semantic similarity search
- "graph": relationship or graph-traversal questions (citations, authorship, method lineage)
- "hybrid": questions needing both retrieval modes

Respond with ONLY one word: vector, graph, or hybrid.

Question: {question}
"""

SYNTHESIZER_PROMPT = """\
You are a technical assistant answering questions about research papers and code.

{memory_section}Retrieved context:
{docs}

Answer the question below. Cite sources inline with [source_doc] markers.

Question: {question}
Answer:"""

_CYPHER_TEMPLATE = """\
You are an expert Neo4j Cypher query generator.

Schema:
{schema}

Rules:
- Use ONLY the node labels and relationship types present in the schema above.
- Always RETURN the relevant nodes or properties (never return the whole graph).
- Use case-insensitive matching: toLower(n.name) = toLower("value").
- Do not use labels or relationship types not in the schema.

Generate a Cypher query to answer: {question}
Cypher:"""

CYPHER_GENERATION_PROMPT = PromptTemplate(
    input_variables=["schema", "question"],
    template=_CYPHER_TEMPLATE,
)


def build_memory_section(snippets: list[str]) -> str:
    if not snippets:
        return ""
    joined = "\n".join(f"- {s}" for s in snippets)
    return f"Relevant past context:\n{joined}\n\n"
