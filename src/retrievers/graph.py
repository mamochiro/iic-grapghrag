from __future__ import annotations

import logging

from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_groq import ChatGroq

from src.config import Config
from src.prompts import CYPHER_GENERATION_PROMPT

logger = logging.getLogger(__name__)

# Write operations that should never appear in a retrieval query
_WRITE_KEYWORDS = frozenset({"DELETE", "DETACH", "DROP", "CREATE", "SET", "REMOVE", "MERGE"})


class _SafeNeo4jGraph(Neo4jGraph):
    """Neo4jGraph that blocks write operations in retrieval queries."""

    def query(self, query: str, params: dict | None = None) -> list[dict]:
        upper = query.upper()
        for kw in _WRITE_KEYWORDS:
            if kw in upper:
                logger.error("Blocked dangerous Cypher (%s): %.200s", kw, query)
                return []
        return super().query(query, params)


class GraphRetriever:
    """Generates and executes read-only Cypher queries against Neo4j."""

    def __init__(self, config: Config) -> None:
        self._graph = _SafeNeo4jGraph(
            url=config.neo4j_uri,
            username=config.neo4j_username,
            password=config.neo4j_password,
        )
        self._graph.refresh_schema()

        llm = ChatGroq(
            model=config.groq_chat_model,
            groq_api_key=config.groq_api_key,
            max_tokens=1024,
        )
        self._chain = GraphCypherQAChain.from_llm(
            llm=llm,
            graph=self._graph,
            verbose=False,
            allow_dangerous_requests=True,
            cypher_prompt=CYPHER_GENERATION_PROMPT,
        )

    def retrieve(self, query: str) -> list[str]:
        try:
            result = self._chain.invoke({"query": query})
            answer = result.get("result", "")
            logger.info("GraphRetriever: got answer of length %d", len(answer))
            return [answer] if answer else []
        except Exception as exc:
            logger.error("GraphRetriever failed: %s", exc)
            return []
