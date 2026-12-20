"""``POST /v1/query`` end to end: real Postgres retrieval, fake embeddings, reranker and LLM."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from documind.api.container import AppContainer
from documind.main import create_app
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from tests.conftest import make_settings
from tests.integration.conftest import EMBEDDING_DIM, REPO_ROOT
from tests.integration.test_retrieval import seed

pytestmark = pytest.mark.integration

TEXTS = [
    "Yıllık ücretli izin süresi hizmeti bir yıldan beş yıla kadar olanlara on dört günden az "
    "olamaz.",
    "Fazla çalışma ücreti yüzde elli zamlı ödenir.",
    "İşyeri hekimi görevlendirilir.",
]


@pytest.fixture
async def app(isolated_database_url: str, redis_url: str, tmp_path: Path) -> AsyncIterator[FastAPI]:
    application = create_app(
        make_settings(
            database_url=isolated_database_url,
            redis_url=redis_url,
            storage_root=tmp_path / "storage",
            alembic_config=REPO_ROOT / "alembic.ini",
            vector_top_k=5,
            lexical_top_k=5,
            fusion_top_k=5,
            rerank_top_k=3,
        )
    )
    async with application.router.lifespan_context(application):
        yield application


@pytest.fixture
async def api(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def fake_llm(app: FastAPI) -> FakeLLMProvider:
    container = app.state.container
    assert isinstance(container, AppContainer)
    llm = container.providers.llm
    assert isinstance(llm, FakeLLMProvider)
    return llm


@pytest.fixture
async def sessions(isolated_database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(isolated_database_url, pool_size=2)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def test_query_answers_with_verified_and_enriched_citations(
    app: FastAPI, api: httpx.AsyncClient, sessions: async_sessionmaker[AsyncSession]
) -> None:
    embed = FakeEmbeddingProvider(dim=EMBEDDING_DIM).embed_sync
    seeded = await seed(sessions, [(t, embed(t)) for t in TEXTS], filename="is_kanunu.md")
    llm = fake_llm(app)
    llm.enqueue(
        {
            "answerable": True,
            "answer": "En az on dört gündür.",
            "citations": [
                {"source_id": "S1", "quote": "on dört günden az olamaz"},
                {"source_id": "S2", "quote": "yıllık izin 30 gündür"},  # invented
            ],
        }
    )
    response = await api.post(
        "/v1/query",
        json={
            "question": "Yıllık ücretli izin süresi en az kaç gün?",
            "collection_id": str(seeded.collection_id),
        },
        headers={"X-Request-ID": "req-42"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["guardrail_verdict"] == "PASSED"
    assert body["answerable"] is True
    assert body["cache_status"] == "MISS"  # looked up, not found; the answer is now cached
    assert body["dropped_citations"] == 1
    assert body["request_id"] == "req-42"
    [citation] = body["citations"]
    assert citation["chunk_id"] == str(seeded.chunk_ids[0])
    assert citation["document_name"] == "is_kanunu.md"
    assert citation["page_start"] == 1
    assert body["usage"]["model"] == "fake-llm"
    assert body["top_rerank_score"] >= 0.4
    assert {"retrieval", "rerank", "llm", "total"} <= set(body["timings"])


async def test_off_topic_question_is_refused_without_an_llm_call(
    app: FastAPI, api: httpx.AsyncClient, sessions: async_sessionmaker[AsyncSession]
) -> None:
    embed = FakeEmbeddingProvider(dim=EMBEDDING_DIM).embed_sync
    seeded = await seed(sessions, [(t, embed(t)) for t in TEXTS])
    response = await api.post(
        "/v1/query",
        json={
            "question": "GDPR maximum fine amount?",
            "collection_id": str(seeded.collection_id),
        },
    )
    body = response.json()
    assert body["guardrail_verdict"] == "NO_EVIDENCE"
    assert body["guard_decision"] == "out_of_scope"
    assert body["answer"] == "Bu bilgi yüklenen belgelerde bulunmuyor."
    assert body["llm_called"] is False
    assert body["usage"] is None
    assert fake_llm(app).calls == []


async def test_unknown_collection_is_404(api: httpx.AsyncClient) -> None:
    response = await api.post(
        "/v1/query", json={"question": "izin?", "collection_id": str(uuid.uuid4())}
    )
    assert response.status_code == 404
