from __future__ import annotations

import json
import logging

import httpx

from src.config import Config

logger = logging.getLogger(__name__)


class AgentMemoryClient:
    """Thin async wrapper around the agentmemory REST API (port 3111)."""

    def __init__(self, config: Config) -> None:
        self._base = config.agentmemory_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {config.agentmemory_secret}"}

    async def recall(self, query: str, top_k: int = 3) -> list[str]:
        """Return relevant past memory snippets for a query."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.post(
                    f"{self._base}/agentmemory/smart-search",
                    json={"query": query, "limit": top_k},
                    headers=self._headers,
                )
                r.raise_for_status()
                try:
                    body = r.json()
                except json.JSONDecodeError:
                    logger.warning("agentmemory returned non-JSON: %.200s", r.text)
                    return []
                hits = body.get("results", [])
                return [h.get("content", "") for h in hits if h.get("content")]
        except Exception as exc:
            logger.warning("agentmemory recall failed: %s", exc)
            return []

    async def store(self, content: str) -> None:
        """Persist an insight or Q&A pair to memory."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.post(
                    f"{self._base}/agentmemory/remember",
                    json={"content": content},
                    headers=self._headers,
                )
                r.raise_for_status()
        except Exception as exc:
            logger.warning("agentmemory store failed: %s", exc)

    async def ping(self) -> bool:
        """Return True if the agentmemory server is reachable."""
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                r = await client.get(
                    f"{self._base}/agentmemory/sessions",
                    headers=self._headers,
                )
                return r.status_code == 200
        except Exception:
            return False
