"""Retrieval against real Postgres + pgvector: vector, lexical, hybrid, and /v1/search."""

from __future__ import annotations

import hashlib
import random
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from documind.core.errors import NotFoundError
from documind.domain.entities import RetrievalMode
from documind.domain.text import fold_case, fold_language_for
from documind.main import create_app
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.reranker.fake import FakeReranker
from documind.repositories import chunk_repo
from documind.services.collections import CollectionService
from documind.services.retrieval.backend import PostgresSearchBackend
from documind.services.retrieval.hybrid import HybridRetriever, RetrievalSettings
from tests.conftest import make_settings
from tests.integration.conftest import EMBEDDING_DIM, REPO_ROOT


@dataclass(frozen=True)
class Seeded:
    collection_id: uuid.UUID
    document_id: uuid.UUID
    chunk_ids: list[uuid.UUID]


@pytest.fixture
async def sessions(isolated_database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(isolated_database_url, pool_size=5)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


def unit(vector: Sequence[float]) -> list[float]:
    norm = sum(x * x for x in vector) ** 0.5
    return [x / norm for x in vector]


def axis(index: int, *, noise: float = 0.0, rng: random.Random | None = None) -> list[float]:
    """A unit vector near basis vector ``index``."""
    rng = rng or random.Random(index)  # noqa: S311 - test data
    return unit([(1.0 if i == index else 0.0) + rng.gauss(0, noise) for i in range(EMBEDDING_DIM)])


async def seed(
    sessions: async_sessionmaker[AsyncSession],
    chunks: Sequence[tuple[str, list[float]]],
    *,
    ts_config: str = "simple",
    name: str | None = None,
    filename: str = "doc.md",
) -> Seeded:
    """One collection with one READY document holding ``chunks`` (content, embedding)."""
    collection = await CollectionService(sessions).create(
        name=name or f"c-{uuid.uuid4().hex[:8]}", ts_config=ts_config, structural_markers=[]
    )
    language = fold_language_for(ts_config)
    async with sessions() as session, session.begin():
        document_id = await session.scalar(
            text(
                "INSERT INTO documents (collection_id, filename, mime_type, storage_uri, "
                "content_sha256, status) VALUES (:c, :f, 'text/markdown', 'local://x', :sha, "
                "'READY') RETURNING id"
            ),
            {
                "c": collection.id,
                "f": filename,
                "sha": hashlib.sha256(filename.encode()).hexdigest(),
            },
        )
        rows = [
            {
                "document_id": document_id,
                "collection_id": collection.id,
                "chunk_index": i,
                "content": content,
                "section_path": None,
                "search_section": None,
                "search_text": fold_case(content, language),
                "page_start": i + 1,
                "page_end": i + 1,
                "token_count": len(content.split()),
                "embedding_model": "test",
                "embedding": vector,
                "ts_config": ts_config,
                "metadata_": {},
            }
            for i, (content, vector) in enumerate(chunks)
        ]
        await chunk_repo.replace_for_document(session, document_id, rows)
    async with sessions() as session:
        ids = (
            await session.scalars(
                text("SELECT id FROM chunks WHERE document_id = :d ORDER BY chunk_index"),
                {"d": document_id},
            )
        ).all()
    return Seeded(collection.id, document_id, list(ids))


class MappedEmbeddings(FakeEmbeddingProvider):
    """Query embeddings chosen by the test, so it controls what vector search finds."""

    def __init__(self, queries: dict[str, list[float]]) -> None:
        super().__init__(dim=EMBEDDING_DIM)
        self._queries = queries

    async def embed_query(self, text: str) -> list[float]:
        return self._queries[text]


def make_retriever(
    sessions: async_sessionmaker[AsyncSession],
    queries: dict[str, list[float]],
    **settings: int,
) -> HybridRetriever:
    return HybridRetriever(
        PostgresSearchBackend(sessions, ef_search=100),
        MappedEmbeddings(queries),
        FakeReranker(),
        RetrievalSettings(**{"vector_top_k": 3, "lexical_top_k": 10, "top_k": 5, **settings}),
    )


async def test_exact_term_is_found_by_lexical_search_when_vector_search_misses_it(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    # Five paraphrase-like chunks sit next to the query in embedding space; the one chunk that
    # contains the exact form code is far away. This is the classic dense-retrieval miss on
    # identifiers, article numbers and product codes (ADR-0004).
    query = "KX-4471 formu nereye verilir"
    distractors = [
        (f"Başvuru formları ilgili birime teslim edilir {i}", axis(0, noise=0.02)) for i in range(5)
    ]
    target = ("KX-4471 numaralı bildirim insan kaynakları müdürlüğüne verilir", axis(7))
    seeded = await seed(sessions, [*distractors, target])
    target_id = seeded.chunk_ids[-1]
    retriever = make_retriever(sessions, {query: axis(0)})

    vector_only = await retriever.retrieve(query, seeded.collection_id, RetrievalMode.VECTOR)
    hybrid = await retriever.retrieve(query, seeded.collection_id, RetrievalMode.HYBRID)

    assert target_id not in [r.hit.chunk_id for r in vector_only.results]
    assert hybrid.lexical_hits[0].chunk_id == target_id
    assert target_id in [r.hit.chunk_id for r in hybrid.results]
    fused_target = next(c for c in hybrid.fused if c.hit.chunk_id == target_id)
    assert fused_target.ranks == {"vector": None, "lexical": 1}
    assert {"embed", "vector", "lexical", "fusion", "total"} <= set(hybrid.timings_ms)


async def test_iterative_scan_fills_k_for_a_small_collection_in_a_big_index(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    rng = random.Random(42)  # noqa: S311 - test data
    big = await seed(
        sessions, [(f"big {i}", axis(0, noise=0.05, rng=rng)) for i in range(2000)], name="big"
    )
    small = await seed(
        sessions, [(f"small {i}", axis(500, noise=0.05, rng=rng)) for i in range(10)], name="small"
    )
    query = axis(0)  # every globally-nearest neighbour belongs to the big collection
    vector_literal = "[" + ",".join(f"{x:.6f}" for x in query) + "]"
    knn = (
        "SELECT id FROM chunks WHERE collection_id = :c "
        "ORDER BY embedding <=> CAST(:v AS vector) LIMIT 10"
    )
    params = {"c": small.collection_id, "v": vector_literal}

    async def force_hnsw(session: AsyncSession) -> None:
        # For a selective filter the planner rightly prefers the collection btree plus an
        # exact sort. Take that option away (rolled back with the transaction) so the HNSW
        # path, the one big collections use, is what gets tested.
        await session.execute(text("DROP INDEX ix_chunks_collection"))
        await session.execute(text("SELECT set_config('enable_seqscan', 'off', true)"))

    async with sessions() as session:
        await force_hnsw(session)
        await session.execute(text("SELECT set_config('hnsw.iterative_scan', 'off', true)"))
        await session.execute(text("SELECT set_config('hnsw.ef_search', '10', true)"))
        plan = "\n".join((await session.scalars(text(f"EXPLAIN {knn}"), params)).all())
        without = (await session.execute(text(knn), params)).all()

    async with sessions() as session:
        await force_hnsw(session)
        with_iterative = await chunk_repo.vector_search(
            session, small.collection_id, query, 10, ef_search=10
        )

    assert "ix_chunks_embedding_hnsw" in plan
    assert len(without) < 10  # the filter discarded the index's only ef_search candidates
    assert len(with_iterative) == 10
    assert {h.chunk_id for h in with_iterative} == set(small.chunk_ids)
    assert all(h.document_id == small.document_id for h in with_iterative)
    assert big.collection_id != small.collection_id
    scores = [h.score for h in with_iterative]
    assert scores == sorted(scores, reverse=True)


async def test_set_local_settings_do_not_leak_to_the_next_transaction(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    seeded = await seed(sessions, [("x", axis(1))])
    async with sessions() as session:
        default_ef = await session.scalar(text("SHOW hnsw.ef_search"))
        default_scan = await session.scalar(text("SHOW hnsw.iterative_scan"))
        await session.commit()
        await chunk_repo.vector_search(session, seeded.collection_id, axis(1), 5, ef_search=123)
        assert await session.scalar(text("SHOW hnsw.ef_search")) == "123"
        assert await session.scalar(text("SHOW hnsw.iterative_scan")) == "relaxed_order"
        await session.commit()
        assert await session.scalar(text("SHOW hnsw.ef_search")) == default_ef
        assert await session.scalar(text("SHOW hnsw.iterative_scan")) == default_scan
    assert default_ef != "123"
    assert default_scan != "relaxed_order"


async def test_equal_scores_are_ordered_by_document_hash_and_chunk_index_not_by_id(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    # Six identical chunks: every score ties in both searches. Chunk ids are random UUIDs, so
    # an id tie-break would return a random permutation (1 in 720 chance to look sorted).
    seeded = await seed(sessions, [("leave policy annual leave", axis(1))] * 6)
    async with sessions() as session:
        vector = await chunk_repo.vector_search(
            session, seeded.collection_id, axis(1), 6, ef_search=100
        )
    async with sessions() as session:
        lexical = await chunk_repo.lexical_search(
            session, seeded.collection_id, "annual leave", 6, ts_config="simple"
        )
    assert [h.chunk_index for h in vector] == list(range(6))
    assert [h.chunk_index for h in lexical] == list(range(6))
    assert len({h.score for h in lexical}) == 1


@pytest.mark.parametrize("query", ["ve ile", "!!!", "   ", "-", '""'])
async def test_queries_without_lexemes_return_nothing_without_errors(
    sessions: async_sessionmaker[AsyncSession], query: str
) -> None:
    seeded = await seed(sessions, [("ve ile bir işçi", axis(1))], ts_config="turkish")
    async with sessions() as session:
        hits = await chunk_repo.lexical_search(
            session, seeded.collection_id, query, 10, ts_config="turkish"
        )
    assert hits == []


async def test_lexical_search_folds_turkish_case_and_ranks_in_unit_interval(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    seeded = await seed(
        sessions,
        [
            ("İşçinin kıdem tazminatı hesaplanır. Kıdem tazminatı tavanı uygulanır.", axis(1)),
            ("İşverenin bildirim yükümlülüğü", axis(2)),
        ],
        ts_config="turkish",
    )
    async with sessions() as session:
        hits = await chunk_repo.lexical_search(
            session, seeded.collection_id, "KIDEM TAZMİNATI", 10, ts_config="turkish"
        )
        websearch = await chunk_repo.lexical_search(
            session, seeded.collection_id, '"kıdem tazminatı" -bildirim', 10, ts_config="turkish"
        )
    assert [h.chunk_id for h in hits] == [seeded.chunk_ids[0]]
    assert 0.0 < hits[0].score < 1.0
    assert [h.chunk_id for h in websearch] == [seeded.chunk_ids[0]]


async def test_any_match_finds_partial_overlap_and_ranks_full_coverage_first(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    seeded = await seed(
        sessions,
        [
            ("yıllık izin süresi on dört gündür", axis(1)),
            ("izin talebi yazılı yapılır", axis(2)),
            ("fazla çalışma ücreti", axis(3)),
        ],
        ts_config="turkish",
    )
    question = "yıllık izin süresi kaç gündür"
    async with sessions() as session:
        any_hits = await chunk_repo.lexical_search(
            session, seeded.collection_id, question, 10, ts_config="turkish"
        )
        all_hits = await chunk_repo.lexical_search(
            session, seeded.collection_id, question, 10, ts_config="turkish", match_all=True
        )
        negated = await chunk_repo.lexical_search(
            session, seeded.collection_id, "izin -yıllık", 10, ts_config="turkish"
        )
    # "kaç" is in no chunk: AND finds nothing, OR still ranks the best-covering chunk first.
    assert all_hits == []
    assert [h.chunk_id for h in any_hits] == seeded.chunk_ids[:2]
    assert any_hits[0].score > any_hits[1].score
    assert [h.chunk_id for h in negated] == [seeded.chunk_ids[1]]  # negation stays an AND


async def test_searches_never_cross_collections(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    first = await seed(sessions, [("ortak kelime birinci", axis(3))])
    second = await seed(sessions, [("ortak kelime ikinci", axis(3))])
    retriever = make_retriever(sessions, {"ortak kelime": axis(3)})
    result = await retriever.retrieve("ortak kelime", first.collection_id, RetrievalMode.HYBRID)
    found = {h.chunk_id for h in (*result.vector_hits, *result.lexical_hits)}
    assert found == set(first.chunk_ids)
    assert not found & set(second.chunk_ids)


async def test_unknown_collection_raises_not_found_from_the_concurrent_searches(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    retriever = make_retriever(sessions, {"q": axis(1)})
    for mode in RetrievalMode:
        with pytest.raises(NotFoundError):
            await retriever.retrieve("q", uuid.uuid4(), mode)


@pytest.fixture
async def api(
    isolated_database_url: str, redis_url: str, tmp_path: Path
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        make_settings(
            database_url=isolated_database_url,
            redis_url=redis_url,
            storage_root=tmp_path / "storage",
            alembic_config=REPO_ROOT / "alembic.ini",
            vector_top_k=5,
            lexical_top_k=5,
            fusion_top_k=5,
            rerank_top_k=2,
        )
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


async def test_search_endpoint_reports_every_stage(
    api: httpx.AsyncClient, sessions: async_sessionmaker[AsyncSession]
) -> None:
    embed = FakeEmbeddingProvider(dim=EMBEDDING_DIM).embed_sync
    texts = [
        "Yıllık ücretli izin süresi en az on dört gündür.",
        "Fazla çalışma ücreti yüzde elli zamlı ödenir.",
        "İşyeri hekimi görevlendirilir.",
    ]
    seeded = await seed(sessions, [(t, embed(t)) for t in texts], filename="is_kanunu.md")

    response = await api.get(
        "/v1/search",
        params={"collection_id": str(seeded.collection_id), "q": "yıllık ücretli izin"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "hybrid_rerank"
    assert len(body["results"]) == 2
    top = body["results"][0]
    assert top["chunk_id"] == str(seeded.chunk_ids[0])
    assert top["document"] == "is_kanunu.md"
    assert top["page_start"] == 1
    assert 0.0 <= top["rerank_score"] <= 1.0
    assert top["lexical_rank"] == 1
    assert body["stages"]["lexical"][0]["chunk_id"] == str(seeded.chunk_ids[0])
    assert body["stages"]["fused"]
    assert {"embed", "vector", "lexical", "fusion", "rerank", "total"} <= set(body["timings_ms"])

    post = await api.post(
        "/v1/search",
        json={
            "collection_id": str(seeded.collection_id),
            "query": "fazla çalışma",
            "mode": "vector",
            "top_k": 1,
        },
    )
    assert post.status_code == 200
    assert post.json()["stages"]["lexical"] == []
    assert len(post.json()["results"]) == 1

    missing = await api.get("/v1/search", params={"collection_id": str(uuid.uuid4()), "q": "x"})
    assert missing.status_code == 404
