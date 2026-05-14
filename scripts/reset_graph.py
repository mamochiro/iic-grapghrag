"""Wipe all nodes and relationships from Neo4j (dev only)."""
from __future__ import annotations

import sys

from neo4j import GraphDatabase

from src.config import get_config


def main() -> None:
    confirm = input("This will DELETE all graph data. Type 'yes' to confirm: ")
    if confirm.strip().lower() != "yes":
        print("Aborted.")
        sys.exit(0)

    cfg = get_config()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password))
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    driver.close()
    print("Graph reset complete.")


if __name__ == "__main__":
    main()
