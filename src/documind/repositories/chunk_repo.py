"""SQL for chunks."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, insert, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from documind.domain.entities import ChunkHit
from documind.domain.text import fold_case, fold_language_for
from documind.models import Chunk, Document

_INSERT_BATCH = 500


async def replace_for_document(
    session: AsyncSession, document_id: uuid.UUID, rows: Sequence[dict[str, Any]]
) -> None:
    """Delete-then-insert inside the caller's transaction: the atomic swap of ADR-0002."""
    await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
    for start in range(0, len(rows), _INSERT_BATCH):
        await session.execute(insert(Chunk), list(rows[start : start + _INSERT_BATCH]))


async def list_for_document(session: AsyncSession, document_id: uuid.UUID) -> list[Chunk]:
    query = select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
    return list((await session.scalars(query)).all())


_HIT_COLUMNS = (
    Chunk.id,
    Chunk.document_id,
    Chunk.chunk_index,
    Chunk.content,
    Chunk.section_path,
    Chunk.page_start,
    Chunk.page_end,
)
# Anything that can become a lexeme; a query without one would only produce an empty tsquery.
_HAS_WORD = re.compile(r"\w", re.UNICODE)


def _hit(row: Any, score: float) -> ChunkHit:
    return ChunkHit(
        chunk_id=row.id,
        document_id=row.document_id,
        chunk_index=row.chunk_index,
        content=row.content,
        section_path=row.section_path,
        page_start=row.page_start,
        page_end=row.page_end,
        score=float(score),
    )


async def vector_search(
    session: AsyncSession,
    collection_id: uuid.UUID,
    query_embedding: Sequence[float],
    k: int,
    *,
    ef_search: int,
) -> list[ChunkHit]:
    """Top-k chunks of one collection by cosine similarity (ADR-0004).

    ``hnsw.iterative_scan = relaxed_order`` (pgvector >= 0.8) lets the HNSW scan continue
    until ``k`` rows survive the ``collection_id`` filter. Without it the index returns
    ``ef_search`` nearest rows of the whole table, and a small collection can come back with
    fewer than ``k`` results, or none. The server default changed between versions (``off`` in
    0.8, ``strict_order`` in 1.0, measured), so it is set explicitly. ``relaxed_order`` scans
    less than ``strict_order`` but may return rows slightly out of order, so the outer query
    sorts them again. For a selective filter the planner may skip HNSW entirely and use the
    ``collection_id`` btree with an exact sort, which is the better plan there.

    Ties are broken by the document's content hash and the chunk index, not by the chunk id:
    ids are new UUIDs on every ingestion, so an id tie-break would reorder equal scores between
    two ingestions of the same files and make the evaluation irreproducible (ADR-0004).

    Both settings are ``set_config(..., is_local => true)``, i.e. ``SET LOCAL``: they live in the
    session's current transaction (SQLAlchemy always opens one) and end with it, so they never
    leak to the next user of the pooled connection. ``SET`` itself cannot take bind parameters.
    """
    await session.execute(
        text("SELECT set_config('hnsw.ef_search', :ef, true)"), {"ef": str(ef_search)}
    )
    await session.execute(text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"))
    distance = Chunk.embedding.cosine_distance(list(query_embedding)).label("distance")
    nearest = (
        select(*_HIT_COLUMNS, distance)
        .where(Chunk.collection_id == collection_id)
        .order_by(distance)
        .limit(k)
        .subquery()
    )
    ordered = (
        select(nearest)
        .join(Document, Document.id == nearest.c.document_id)
        .order_by(nearest.c.distance, Document.content_sha256, nearest.c.chunk_index)
    )
    rows = (await session.execute(ordered)).all()
    return [_hit(row, 1.0 - float(row.distance)) for row in rows]


async def lexical_search(
    session: AsyncSession,
    collection_id: uuid.UUID,
    query: str,
    k: int,
    *,
    ts_config: str,
    match_all: bool = False,
) -> list[ChunkHit]:
    """Top-k chunks by ``ts_rank_cd(tsv, q, 32)`` with the collection's text-search config.

    The query is folded with the same ``fold_case`` as the indexed ``search_text`` (ADR-0011);
    doing it here means no caller can forget it. ``websearch_to_tsquery`` accepts free user
    text (quotes, ``or``, ``-``) without syntax errors. A query that yields no lexemes
    (punctuation only, or only stop words such as "ve ile") returns no rows instead of a
    NOTICE and a full scan. Normalisation 32 maps the rank to rank / (rank + 1), into [0, 1).

    ``websearch_to_tsquery`` ANDs all terms, so a natural-language question ("KX-4471 formu
    nereye verilir") only matches chunks containing *every* word, including "nereye". For a
    recall stage that feeds RRF that is far too strict. Unless ``match_all`` is set, the
    top-level ``&`` operators are relaxed to ``|``: phrases (``<->``) and negations (``& !``)
    keep their meaning, and ``ts_rank_cd`` still ranks chunks that cover more terms higher.

    ``ts_rank_cd`` ties are frequent (chunks matching the same terms equally often). They are
    broken by document content hash and chunk index, which are stable across ingestions; the
    chunk id is not (see ``vector_search``).
    """
    folded = fold_case(query, fold_language_for(ts_config))
    if not _HAS_WORD.search(folded):
        return []
    rows = (
        await session.execute(
            text(
                """
                WITH parsed AS (
                    SELECT websearch_to_tsquery(CAST(:cfg AS regconfig), :query) AS q
                ),
                q AS (
                    SELECT CASE
                        WHEN :match_all OR numnode(parsed.q) = 0 THEN parsed.q
                        ELSE CAST(
                            regexp_replace(CAST(parsed.q AS text), ' & (?!!)', ' | ', 'g')
                            AS tsquery
                        )
                    END AS q
                    FROM parsed
                )
                SELECT c.id, c.document_id, c.chunk_index, c.content, c.section_path,
                       c.page_start, c.page_end, ts_rank_cd(c.tsv, q.q, 32) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                CROSS JOIN q
                WHERE numnode(q.q) > 0 AND c.collection_id = :collection AND c.tsv @@ q.q
                ORDER BY score DESC, d.content_sha256, c.chunk_index
                LIMIT :k
                """
            ),
            {
                "cfg": ts_config,
                "query": folded,
                "collection": collection_id,
                "k": k,
                "match_all": match_all,
            },
        )
    ).all()
    return [_hit(row, row.score) for row in rows]
