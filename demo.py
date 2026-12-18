"""Fast vector search demo with Postgres and pgvector.

Part A: search 30 short texts by meaning (real embeddings, saved in embeddings.json).
Part B: search 100,000 vectors with and without an HNSW index, and measure
        the two things that matter: time and recall.

Run:  docker compose up -d --wait
      python3 demo.py
      docker compose down -v      (when you are done)

Needs Docker. Needs no key and no Python packages.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROWS = 100_000        # vectors in part B
DIMENSIONS = 256
QUERIES = 5           # searches per measurement; the table shows the average
TOP = 10


def psql(sql: str) -> list[str]:
    """Run SQL inside the database container. Returns the output lines."""
    done = subprocess.run(
        ["docker", "compose", "exec", "-T", "db",
         "psql", "-U", "postgres", "-d", "demo", "-At", "-q", "-v", "ON_ERROR_STOP=1", "-f", "-"],
        input=sql, capture_output=True, text=True, cwd=HERE)
    if done.returncode != 0:
        sys.exit(f"Database error:\n{done.stderr.strip()}")
    return [line for line in done.stdout.splitlines() if line.strip()]


def vector(numbers: list[float]) -> str:
    return "'[" + ",".join(str(n) for n in numbers) + "]'"


def part_a() -> None:
    print("PART A: search by meaning (30 texts, real embeddings)\n")
    data = json.loads((HERE / "embeddings.json").read_text())
    rows = ",\n".join(
        "(" + "'" + item["text"].replace("'", "''") + "', " + vector(item["embedding"]) + ")"
        for item in data["texts"])
    psql(f"""
        CREATE EXTENSION IF NOT EXISTS vector;
        DROP TABLE IF EXISTS docs;
        CREATE TABLE docs (id serial PRIMARY KEY, body text, embedding vector({data['dimensions']}));
        INSERT INTO docs (body, embedding) VALUES {rows};
    """)
    for question in data["questions"]:
        print(f"  Q: {question['text']}")
        # <=> is the cosine distance: smaller means closer in meaning.
        lines = psql(f"""
            SELECT round((embedding <=> {vector(question['embedding'])})::numeric, 3) || '  ' || body
            FROM docs ORDER BY embedding <=> {vector(question['embedding'])} LIMIT 3;
        """)
        for line in lines:
            print(f"     {line}")
        print()


def search(query_id: int, ef_search: int | None) -> tuple[list[str], float, str]:
    """One search. Returns the ids found, the milliseconds, and how Postgres did it."""
    setting = f"SET hnsw.ef_search = {ef_search};" if ef_search else ""
    query = f"""SELECT id FROM items
                ORDER BY embedding <=> (SELECT embedding FROM queries WHERE id = {query_id})
                LIMIT {TOP}"""
    ids = psql(f"{setting} {query};")
    plan = json.loads("".join(psql(f"{setting} EXPLAIN (ANALYZE, FORMAT JSON) {query};")))[0]
    text = json.dumps(plan["Plan"])
    how = "index scan" if "Index Scan" in text else "full scan"
    return ids, plan["Execution Time"], how


def measure(ef_search: int | None, exact: dict[int, list[str]] | None):
    """Average over a few searches. Recall = share of the true top 10 that was found."""
    times, recalls, found, how = [], [], {}, ""
    for query_id in range(1, QUERIES + 1):
        ids, ms, how = search(query_id, ef_search)
        found[query_id] = ids
        times.append(ms)
        if exact:
            recalls.append(len(set(ids) & set(exact[query_id])) / TOP)
    recall = sum(recalls) / len(recalls) if recalls else 1.0
    return found, sum(times) / len(times), recall, how


def part_b() -> None:
    print(f"PART B: {ROWS:,} vectors of {DIMENSIONS} numbers, top {TOP}, average of {QUERIES} searches\n")
    random_vector = (f"(SELECT array_agg(random() * 2 - 1) FROM generate_series(1, {DIMENSIONS}) "
                     "WHERE g = g)::vector")
    print("  filling the table ...", flush=True)
    psql(f"""
        DROP TABLE IF EXISTS items; DROP TABLE IF EXISTS queries;
        CREATE TABLE items (id serial PRIMARY KEY, embedding vector({DIMENSIONS}));
        INSERT INTO items (embedding) SELECT {random_vector} FROM generate_series(1, {ROWS}) g;
        CREATE TABLE queries (id serial PRIMARY KEY, embedding vector({DIMENSIONS}));
        INSERT INTO queries (embedding) SELECT {random_vector} FROM generate_series(1, {QUERIES}) g;
        ANALYZE items;
    """)

    results = []
    exact, ms, _, how = measure(None, None)          # no index yet: every row is compared
    results.append(("no index", how, ms, 1.0))

    print("  building the HNSW index ...", flush=True)
    started = time.perf_counter()
    psql("CREATE INDEX ON items USING hnsw (embedding vector_cosine_ops);")
    build_seconds = time.perf_counter() - started

    for ef_search in (40, 100, 200):                 # 40 is the default
        _, ms, recall, how = measure(ef_search, exact)
        results.append((f"HNSW, ef_search={ef_search}", how, ms, recall))

    size = psql("SELECT pg_size_pretty(pg_relation_size(indexrelid)) FROM pg_index "
                "WHERE indrelid = 'items'::regclass AND NOT indisprimary;")[0]

    print(f"\n  {'search':<22}{'how':<13}{'milliseconds':>13}{'recall':>9}")
    for name, how, ms, recall in results:
        print(f"  {name:<22}{how:<13}{ms:>13.2f}{recall:>8.0%}")
    print(f"\n  The index took {build_seconds:.0f} seconds to build and uses {size}.")
    print("  Recall = how many of the true 10 best results the index found.")


if __name__ == "__main__":
    part_a()
    part_b()
