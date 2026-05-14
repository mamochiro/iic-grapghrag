"""Print node counts by label, top-degree nodes, and orphan rate."""
from __future__ import annotations

from neo4j import GraphDatabase

from src.config import get_config
from src.schema import NODE_LABELS


def main() -> None:
    cfg = get_config()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_username, cfg.neo4j_password))

    with driver.session() as session:
        print("=== Node counts by label ===")
        for label in NODE_LABELS:
            count = session.run(f"MATCH (n:{label}) RETURN count(n) AS c").single()["c"]
            print(f"  {label}: {count}")

        print("\n=== Top-10 nodes by degree ===")
        rows = session.run(
            "MATCH (n) RETURN labels(n)[0] AS label, "
            "coalesce(n.id, n.name, '(no id)') AS name, "
            "size([(n)-[]-() | 1]) AS degree ORDER BY degree DESC LIMIT 10"
        )
        for r in rows:
            print(f"  [{r['label']}] {r['name']} — degree {r['degree']}")

        print("\n=== Orphan rate ===")
        total = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        orphans = session.run(
            "MATCH (n) WHERE NOT (n)--() RETURN count(n) AS c"
        ).single()["c"]
        rate = (orphans / total * 100) if total else 0
        print(f"  {orphans}/{total} nodes have no relationships ({rate:.1f}%)")

    driver.close()


if __name__ == "__main__":
    main()
