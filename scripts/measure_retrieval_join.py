"""Measure what the ``documents`` JOIN costs the retrieval queries (input for ADR-0014).

    uv run python scripts/measure_retrieval_join.py --chunks 100000 --documents 200 --runs 15

Builds a scratch database ``documind_joinbench_*`` on the compose Postgres with one large
synthetic collection (``--chunks`` chunks over ``--documents`` documents, random unit
embeddings, text drawn from a fixed vocabulary) and one small collection of 500 chunks next to
it, builds the HNSW and GIN indexes as the migrations define them, then runs
``EXPLAIN (ANALYZE, BUFFERS)`` on four queries per collection, ``--runs`` times each:

* ``vector_join``: the production vector query (top-k in a subquery, JOIN for the tie-break);
* ``vector_nojoin``: the same without the JOIN (tie-break on chunk index only);
* ``lexical_join``: the production lexical query (JOIN before ``ORDER BY ... LIMIT``);
* ``lexical_nojoin``: the same without the JOIN.

It prints median and p95 execution time, and the plan of the first run of each production
query. The database is dropped afterwards. No model, no corpus: the numbers are about the plan.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.measure_worker_memory import admin, migrate

DIM = 1024
VOCAB = [f"terim{i}" for i in range(3000)]

VECTOR_JOIN = """
SELECT n.* FROM (
    SELECT c.id, c.document_id, c.chunk_index, c.embedding <=> CAST(:q AS vector) AS distance
    FROM chunks c WHERE c.collection_id = :coll
    ORDER BY distance LIMIT :k
) n JOIN documents d ON d.id = n.document_id
ORDER BY n.distance, d.content_sha256, n.chunk_index
"""
VECTOR_NOJOIN = """
SELECT n.* FROM (
    SELECT c.id, c.document_id, c.chunk_index, c.embedding <=> CAST(:q AS vector) AS distance
    FROM chunks c WHERE c.collection_id = :coll
    ORDER BY distance LIMIT :k
) n
ORDER BY n.distance, n.chunk_index
"""
LEXICAL = """
WITH q AS (SELECT to_tsquery('simple', :tsq) AS q)
SELECT c.id, c.document_id, c.chunk_index, ts_rank_cd(c.tsv, q.q, 32) AS score
FROM chunks c {join} CROSS JOIN q
WHERE c.collection_id = :coll AND c.tsv @@ q.q
ORDER BY score DESC{tiebreak}, c.chunk_index
LIMIT :k
"""
QUERIES = {
    "vector_join": VECTOR_JOIN,
    "vector_nojoin": VECTOR_NOJOIN,
    "lexical_join": LEXICAL.format(
        join="JOIN documents d ON d.id = c.document_id", tiebreak=", d.content_sha256"
    ),
    "lexical_nojoin": LEXICAL.format(join="", tiebreak=""),
}


async def populate(conn: AsyncConnection, coll: uuid.UUID, chunks: int, documents: int) -> None:
    await conn.execute(
        text("INSERT INTO collections (id, name, ts_config) VALUES (:id, :n, 'simple')"),
        {"id": coll, "n": f"bench-{coll.hex[:6]}"},
    )
    await conn.execute(
        text(
            """
            INSERT INTO documents (collection_id, filename, mime_type, storage_uri,
                                   content_sha256, status, version, chunk_count)
            SELECT CAST(:coll AS uuid), 'doc' || g || '.pdf', 'application/pdf', 'bench://' || g,
                   encode(sha256(convert_to(CAST(CAST(:coll AS uuid) AS text) || g, 'UTF8')),
                          'hex'), 'READY', 1,
                   :per_doc
            FROM generate_series(1, :docs) g
            """
        ),
        {"coll": str(coll), "docs": documents, "per_doc": max(1, chunks // documents)},
    )
    vocab = VOCAB
    await conn.execute(
        text(
            """
            WITH docs AS (
                SELECT id, row_number() OVER (ORDER BY id) - 1 AS n
                FROM documents WHERE collection_id = CAST(:coll AS uuid)
            ), raw AS (
                SELECT g, (SELECT array_agg(random() - 0.5) FROM generate_series(1, :dim)
                           WHERE g > 0) AS v,
                       (SELECT string_agg((CAST(:vocab AS text[]))[1 + floor(random() * 3000)::int],
                                          ' ')
                        FROM generate_series(1, 120) WHERE g > 0) AS body
                FROM generate_series(1, :chunks) g
            )
            INSERT INTO chunks (document_id, collection_id, chunk_index, content, page_start,
                                page_end, token_count, embedding_model, embedding, ts_config,
                                search_text)
            SELECT d.id, CAST(:coll AS uuid), (raw.g - 1) / :docs, raw.body, 1, 1, 450, 'bench',
                   l2_normalize(CAST(raw.v AS vector)), 'simple', raw.body
            FROM raw JOIN docs d ON d.n = (raw.g - 1) % :docs
            """
        ),
        {"coll": str(coll), "docs": documents, "chunks": chunks, "dim": DIM, "vocab": vocab},
    )


async def explain(conn: AsyncConnection, sql: str, params: dict[str, Any]) -> tuple[float, Any]:
    result = await conn.execute(text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}"), params)
    plan = result.scalar_one()
    plan = json.loads(plan) if isinstance(plan, str) else plan
    return float(plan[0]["Execution Time"]), plan[0]["Plan"]


def plan_lines(node: dict[str, Any], depth: int = 0) -> list[str]:
    label = node["Node Type"]
    if "Index Name" in node:
        label += f" using {node['Index Name']}"
    line = (
        f"{'  ' * depth}{label} (rows={node.get('Actual Rows')}, "
        f"time={node.get('Actual Total Time')} ms)"
    )
    return [line] + [x for child in node.get("Plans", []) for x in plan_lines(child, depth + 1)]


async def bench(args: argparse.Namespace) -> int:
    db = f"documind_joinbench_{uuid.uuid4().hex[:8]}"
    db_url = args.server_url.rsplit("/", 1)[0] + f"/{db}"
    await admin(args.server_url, f'CREATE DATABASE "{db}"')
    engine = create_async_engine(db_url, isolation_level="AUTOCOMMIT")
    rng = random.Random(7)  # noqa: S311 - synthetic benchmark data
    try:
        await asyncio.to_thread(migrate, db_url)
        big, small = uuid.uuid4(), uuid.uuid4()
        async with engine.connect() as conn:
            await conn.execute(text("DROP INDEX ix_chunks_embedding_hnsw"))
            print(f"inserting {args.chunks} + 500 synthetic chunks", file=sys.stderr)
            await populate(conn, big, args.chunks, args.documents)
            await populate(conn, small, 500, 5)
            print("building the HNSW index", file=sys.stderr)
            await conn.execute(text("SET maintenance_work_mem = '512MB'"))
            # A parallel build puts maintenance_work_mem in /dev/shm, which is 64 MB in the
            # compose container ("could not resize shared memory segment"): build serially.
            await conn.execute(text("SET max_parallel_maintenance_workers = 0"))
            await conn.execute(
                text(
                    "CREATE INDEX ix_chunks_embedding_hnsw ON chunks USING hnsw "
                    "(embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
                )
            )
            await conn.execute(text("VACUUM ANALYZE"))
            # Production sets these with SET LOCAL per query transaction; this dedicated
            # autocommit connection sets them once for the session.
            await conn.execute(text("SET hnsw.ef_search = 100"))
            await conn.execute(text("SET hnsw.iterative_scan = relaxed_order"))
            print("| collection | query | median ms | p95 ms |")
            print("|---|---|---|---|")
            plans: dict[str, Any] = {}
            for coll_name, coll in (("large", big), ("small", small)):
                times: dict[str, list[float]] = {name: [] for name in QUERIES}
                for _ in range(args.runs):
                    vec = [rng.gauss(0, 1) for _ in range(DIM)]
                    params = {
                        "q": "[" + ",".join(f"{x:.5f}" for x in vec) + "]",
                        "coll": coll,
                        "k": 50,
                        "tsq": " | ".join(rng.sample(VOCAB, 6)),
                    }
                    # Shuffled per run: the first query of a run reads the HNSW pages for the
                    # new vector cold, which would otherwise always penalise the same query.
                    order = list(QUERIES.items())
                    rng.shuffle(order)
                    for name, sql in order:
                        ms, plan = await explain(conn, sql, params)
                        times[name].append(ms)
                        plans.setdefault(f"{coll_name}/{name}", plan)
                for name, values in times.items():
                    values.sort()
                    p95 = values[min(len(values) - 1, round(0.95 * (len(values) - 1)))]
                    print(f"| {coll_name} | {name} | {statistics.median(values):.2f} | {p95:.2f} |")
            for key in ("large/vector_join", "large/lexical_join"):
                print(f"\n{key}:")
                print("\n".join(plan_lines(plans[key])))
    finally:
        await engine.dispose()
        await admin(args.server_url, f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", type=int, default=100_000)
    parser.add_argument("--documents", type=int, default=200)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument(
        "--server-url", default="postgresql+asyncpg://documind:documind@localhost:5432/postgres"
    )
    return asyncio.run(bench(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
