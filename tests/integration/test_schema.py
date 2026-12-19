"""Behaviour of the migrated schema: indexes, generated tsvector, cascades, constraints."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from documind.domain.text import fold_case
from tests.integration.conftest import EMBEDDING_DIM

VECTOR_LITERAL = "[" + ",".join(["0.01"] * EMBEDDING_DIM) + "]"


@pytest.fixture
async def conn(migrated_database_url: str) -> AsyncIterator[AsyncConnection]:
    """A connection whose work is rolled back after each test."""
    engine = create_async_engine(migrated_database_url)
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            yield connection
        finally:
            await transaction.rollback()
    await engine.dispose()


async def _collection(conn: AsyncConnection, ts_config: str = "simple") -> uuid.UUID:
    return (
        await conn.execute(
            text(
                "INSERT INTO collections (name, ts_config) "
                "VALUES (:name, CAST(:cfg AS regconfig)) RETURNING id"
            ),
            {"name": f"c-{uuid.uuid4().hex[:8]}", "cfg": ts_config},
        )
    ).scalar_one()


async def _document(conn: AsyncConnection, collection_id: uuid.UUID, sha: str = "a") -> uuid.UUID:
    return (
        await conn.execute(
            text(
                "INSERT INTO documents (collection_id, filename, mime_type, storage_uri, "
                "content_sha256) VALUES (:c, 'f.pdf', 'application/pdf', 'local://f', :sha) "
                "RETURNING id"
            ),
            {"c": collection_id, "sha": sha * 64},
        )
    ).scalar_one()


async def _chunk(
    conn: AsyncConnection,
    document_id: uuid.UUID,
    collection_id: uuid.UUID,
    *,
    section_path: str | None,
    content: str,
    ts_config: str = "simple",
    page_start: int = 1,
    page_end: int = 1,
) -> uuid.UUID:
    return (
        await conn.execute(
            text(
                "INSERT INTO chunks (document_id, collection_id, chunk_index, content, "
                "section_path, search_section, search_text, page_start, page_end, token_count, "
                "embedding_model, embedding, ts_config) VALUES (:d, :c, 0, :content, :section, "
                ":search_section, :search_text, :ps, :pe, 5, 'fake', "
                "CAST(:emb AS vector), CAST(:cfg AS regconfig)) RETURNING id"
            ),
            {
                "d": document_id,
                "c": collection_id,
                "content": content,
                "section": section_path,
                # What the pipeline writes (ADR-0011); English/simple text folds like lower().
                "search_section": fold_case(section_path) if section_path else None,
                "search_text": fold_case(content),
                "ps": page_start,
                "pe": page_end,
                "emb": VECTOR_LITERAL,
                "cfg": ts_config,
            },
        )
    ).scalar_one()


# ------------------------------------------------------------------ indexes


async def test_expected_indexes_exist_with_the_right_definition(conn: AsyncConnection) -> None:
    query = text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'")
    defs: dict[str, str] = {row.indexname: row.indexdef for row in await conn.execute(query)}

    hnsw = defs["ix_chunks_embedding_hnsw"]
    assert "USING hnsw (embedding vector_cosine_ops)" in hnsw
    assert "m='16'" in hnsw
    assert "ef_construction='64'" in hnsw
    assert "USING gin (tsv)" in defs["ix_chunks_tsv_gin"]
    assert "USING brin (created_at)" in defs["ix_query_logs_created_brin"]
    assert "WHERE (status = 'QUEUED'::job_status)" in defs["ix_ingestion_jobs_queued_run_after"]
    assert "(collection_id, status)" in defs["ix_documents_collection_status"]
    assert "(collection_id)" in defs["ix_chunks_collection"]
    assert "UNIQUE" in defs["uq_documents_collection_sha"]
    assert "UNIQUE" in defs["uq_chunks_document_index"]


async def test_embedding_column_has_configured_dimension(conn: AsyncConnection) -> None:
    column_type = await conn.scalar(
        text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
        )
    )
    assert column_type == f"vector({EMBEDDING_DIM})"


async def test_pgvector_is_at_least_0_8(conn: AsyncConnection) -> None:
    version = await conn.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'"))
    major, minor = (int(part) for part in str(version).split(".")[:2])
    assert (major, minor) >= (0, 8)


# ------------------------------------------------------------------ tsvector weights


async def test_tsv_weights_section_path_a_and_content_b(conn: AsyncConnection) -> None:
    coll = await _collection(conn)
    doc = await _document(conn, coll)
    chunk = await _chunk(
        conn,
        doc,
        coll,
        section_path="Leave Policy",
        content="Annual leave is fourteen days",
    )
    rows = (
        await conn.execute(
            text("SELECT lexeme, weights FROM chunks, unnest(tsv) WHERE chunks.id = :id"),
            {"id": chunk},
        )
    ).all()
    weights = {lexeme: set(w) for lexeme, w in rows}

    assert weights["policy"] == {"A"}  # heading only
    assert weights["annual"] == {"B"}  # content only
    assert weights["fourteen"] == {"B"}
    assert weights["leave"] == {"A", "B"}  # in both


async def test_tsv_uses_the_row_ts_config(conn: AsyncConnection) -> None:
    coll = await _collection(conn, "english")
    doc = await _document(conn, coll)
    chunk = await _chunk(
        conn, doc, coll, section_path=None, content="Employees are running", ts_config="english"
    )
    lexemes = set(
        (
            await conn.execute(
                text("SELECT lexeme FROM chunks, unnest(tsv) WHERE chunks.id = :id"), {"id": chunk}
            )
        ).scalars()
    )
    assert lexemes == {"employe", "run"}  # English stemming, stop word "are" removed


async def test_lexical_query_matches_generated_tsv(conn: AsyncConnection) -> None:
    coll = await _collection(conn)
    doc = await _document(conn, coll)
    await _chunk(conn, doc, coll, section_path="Remote Work", content="Work from home twice a week")
    hits = await conn.scalar(
        text(
            "SELECT count(*) FROM chunks WHERE collection_id = :c "
            "AND tsv @@ websearch_to_tsquery(ts_config, 'remote home')"
        ),
        {"c": coll},
    )
    assert hits == 1


# ------------------------------------------------------------------ cascades and constraints


async def test_deleting_a_collection_cascades(conn: AsyncConnection) -> None:
    coll = await _collection(conn)
    doc = await _document(conn, coll)
    await _chunk(conn, doc, coll, section_path=None, content="x")
    await conn.execute(text("INSERT INTO ingestion_jobs (document_id) VALUES (:d)"), {"d": doc})
    await conn.execute(
        text(
            "INSERT INTO query_logs (request_id, collection_id, total_ms, cache_status, "
            "guardrail_verdict, retrieval_mode) VALUES ('r', :c, 1, 'MISS', 'PASSED', 'hybrid')"
        ),
        {"c": coll},
    )

    await conn.execute(text("DELETE FROM collections WHERE id = :c"), {"c": coll})

    for table, column, value in [
        ("documents", "collection_id", coll),
        ("chunks", "document_id", doc),
        ("ingestion_jobs", "document_id", doc),
    ]:
        remaining = await conn.scalar(
            text(f"SELECT count(*) FROM {table} WHERE {column} = :v"),  # noqa: S608 - fixed names
            {"v": value},
        )
        assert remaining == 0, table
    # Query logs are history: they survive with collection_id set to NULL.
    orphaned = await conn.scalar(
        text("SELECT count(*) FROM query_logs WHERE request_id = 'r' AND collection_id IS NULL")
    )
    assert orphaned == 1


async def test_deleting_a_document_cascades_to_chunks_and_jobs(conn: AsyncConnection) -> None:
    coll = await _collection(conn)
    doc = await _document(conn, coll)
    await _chunk(conn, doc, coll, section_path=None, content="x")
    await conn.execute(text("INSERT INTO ingestion_jobs (document_id) VALUES (:d)"), {"d": doc})
    await conn.execute(text("DELETE FROM documents WHERE id = :d"), {"d": doc})
    for table in ("chunks", "ingestion_jobs"):
        count = text(f"SELECT count(*) FROM {table} WHERE document_id = :d")  # noqa: S608
        assert await conn.scalar(count, {"d": doc}) == 0, table


async def test_same_content_twice_in_a_collection_is_rejected(conn: AsyncConnection) -> None:
    coll = await _collection(conn)
    await _document(conn, coll, sha="b")
    with pytest.raises(IntegrityError, match="uq_documents_collection_sha"):
        async with conn.begin_nested():
            await _document(conn, coll, sha="b")


async def test_invalid_page_range_is_rejected(conn: AsyncConnection) -> None:
    coll = await _collection(conn)
    doc = await _document(conn, coll)
    with pytest.raises(IntegrityError, match="ck_chunks_page_range"):
        async with conn.begin_nested():
            await _chunk(conn, doc, coll, section_path=None, content="x", page_start=3, page_end=2)
