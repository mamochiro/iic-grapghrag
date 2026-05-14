from __future__ import annotations

import logging

from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from src.config import Config
from src.prompts import CYPHER_GENERATION_PROMPT
from src.schema import NODE_LABELS, RELATIONSHIP_TYPES

logger = logging.getLogger(__name__)


class GraphRetriever:
    """Generates and executes Cypher queries against Neo4j using NVIDIA NIM."""

    def __init__(self, config: Config) -> None:
        self._graph = Neo4jGraph(
            url=config.neo4j_uri,
            username=config.neo4j_username,
            password=config.neo4j_password,
        )
        self._graph.refresh_schema()

        llm = ChatNVIDIA(
            model=config.nvidia_chat_model,
            api_key=config.nvidia_api_key,
            max_tokens=1024,
        )
        self._chain = GraphCypherQAChain.from_llm(
            llm=llm,
            graph=self._graph,
            verbose=True,
            allow_dangerous_requests=True,
            cypher_prompt=CYPHER_GENERATION_PROMPT,
        )
        self._node_labels = NODE_LABELS
        self._rel_types = RELATIONSHIP_TYPES

    def retrieve(self, query: str) -> list[str]:
        try:
            result = self._chain.invoke({"query": query})
            answer = result.get("result", "")
            logger.info("GraphRetriever: got answer of length %d", len(answer))
            return [answer] if answer else []
        except Exception as exc:
            logger.error("GraphRetriever failed: %s", exc)
            return []
