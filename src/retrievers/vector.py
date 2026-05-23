from __future__ import annotations

import logging

from langchain_neo4j import Neo4jVector  # stores and queries the vector index inside Neo4j — no separate vector DB (Pinecone, Qdrant) needed
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings  # nv-embedqa-e5-v5 is tuned for retrieval QA; outperforms general-purpose embedding models on passage ranking

from src.config import Config

logger = logging.getLogger(__name__)


class VectorRetriever:
    """Semantic search over the Neo4j vector index using NVIDIA NIM embeddings."""

    def __init__(self, config: Config) -> None:
        embeddings = NVIDIAEmbeddings(
            model=config.nvidia_embedding_model,
            api_key=config.nvidia_api_key,
        )
        self._store = Neo4jVector(
            embedding=embeddings,
            url=config.neo4j_uri,
            username=config.neo4j_username,
            password=config.neo4j_password,
            index_name="doc_vector_index",
            node_label="VectorChunk",
            text_node_property="text",
            embedding_node_property="embedding",
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        try:
            docs = self._store.similarity_search(query, k=top_k)
            results = [f"[{d.metadata.get('source_doc', 'unknown')}]\n{d.page_content}" for d in docs]
            logger.info("VectorRetriever: %d results for %r", len(results), query)
            return results
        except Exception as exc:
            logger.error("VectorRetriever failed: %s", exc)
            return []
