"""Quick health check: Neo4j ping + DATA_URLS presence + agentmemory ping."""
from __future__ import annotations

import asyncio
import sys

from neo4j import GraphDatabase

from src.config import get_config
from src.memory import AgentMemoryClient


def check_neo4j(uri: str, user: str, password: str) -> bool:
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        driver.close()
        print(f"[OK] Neo4j reachable at {uri}")
        return True
    except Exception as exc:
        print(f"[FAIL] Neo4j: {exc}")
        return False


def check_data_urls(raw: str) -> bool:
    urls = [u.strip() for u in raw.split(",") if u.strip()] if raw else []
    if urls:
        print(f"[OK] DATA_URLS configured: {len(urls)} URL(s)")
    else:
        print("[WARN] DATA_URLS is empty — run: python -m src.ingest --urls <url1> <url2>")
    return True  # non-fatal


async def check_agentmemory(client: AgentMemoryClient) -> bool:
    ok = await client.ping()
    if ok:
        print("[OK] agentmemory reachable")
    else:
        print("[WARN] agentmemory not reachable — run: docker compose up -d agentmemory")
    return True  # non-fatal


async def main() -> None:
    cfg = get_config()
    results = [
        check_neo4j(cfg.neo4j_uri, cfg.neo4j_username, cfg.neo4j_password),
        check_data_urls(cfg.data_urls),
        await check_agentmemory(AgentMemoryClient(cfg)),
    ]
    if not all(results):
        sys.exit(1)
    print("\nSmoke test passed.")


if __name__ == "__main__":
    asyncio.run(main())
