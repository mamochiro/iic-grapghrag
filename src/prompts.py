from __future__ import annotations

from langchain_core.prompts import PromptTemplate

# Single source of truth — referenced by both no_data_node and the synthesizer prompt
NO_DATA_ANSWER = "I don't have relevant information about this in the knowledge base."

SYNTHESIZER_PROMPT = f"""\
You are a technical assistant answering questions about the IIC knowledge base.

{{memory_section}}Retrieved context:
{{docs}}

Instructions:
- Answer ONLY using information from the retrieved context above.
- If the question asks for a count or number and the context does not explicitly state it, say you cannot determine the exact number from the available context and describe what IS available instead.
- If the context does not contain enough information to answer the question, respond with exactly: "{NO_DATA_ANSWER}"
- Do NOT guess, infer counts, or use general knowledge not present in the context.
- Cite sources inline with [source_doc] markers when context is used.

Question: {{question}}
Answer:"""

_CYPHER_TEMPLATE = """\
You are an expert Neo4j Cypher query generator.

Schema:
{schema}

Rules:
- Use ONLY the node labels and relationship types present in the schema above.
- NEVER use the VectorChunk label — it is an internal indexing node, not a semantic entity.
- Always RETURN the relevant nodes or properties (never return the whole graph).
- Use case-insensitive matching: toLower(n.id) = toLower("value").
- Do not use labels or relationship types not in the schema.
- For "how many X" questions, use COUNT() on the appropriate label: MATCH (n:Label) RETURN count(n).
- All data in this graph belongs to the same IIC project. Do NOT add a project filter unless there is a specific node property to filter on. If the question says "in project iic", simply count or list all nodes of the relevant label.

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
