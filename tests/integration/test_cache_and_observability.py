"""Phase 5 end to end on real Postgres and Redis 8: the answer cache (ADR-0006), API keys and
rate limiting (ADR-0015), query_logs and /v1/metrics (ADR-0008).

Fake embeddings, reranker and LLM only (no paid APIs in tests or CI, see CONTRIBUTING.md).
The fake embedding is a feature hash: similar questions are close but not identical, so the
semantic-cache tests set a low threshold and assert the measured similarity, to show which rule
decided.
"""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from documind.api.container import AppContainer
from documind.main import create_app
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from tests.conftest import make_settings
from tests.integration.conftest import EMBEDDING_DIM, REPO_ROOT
from tests.integration.ingestion_support import ingestion_env, markdown
from tests.integration.test_retrieval import Seeded, seed

pytestmark = pytest.mark.integration

LEAVE = (
    "Yıllık ücretli izin süresi hizmeti bir yıldan beş yıla kadar olanlara on dört günden az "
    "olamaz."
)
REVENUE = "Şirketin 2023 yılı geliri 120 milyon TL, 2024 yılı geliri 150 milyon TL olmuştur."
ARTICLES = (
    "Madde 17 bildirim sürelerini düzenler. Madde 18 feshin geçerli sebebe dayandırılmasını "
    "düzenler."
)
TEXTS = [LEAVE, REVENUE, ARTICLES]
LEAVE_QUESTION = "Yıllık ücretli izin süresi en az kaç gün?"
LEAVE_ANSWER = {
    "answerable": True,
    "answer": "En az on dört gündür.",
    "citations": [{"source_id": "S1", "quote": "on dört günden az olamaz"}],
}
DEAD_REDIS = "redis://127.0.0.1:1/0"  # nothing listens on port 1


def leave_answer() -> dict[str, Any]:
    return dict(LEAVE_ANSWER)


def answer_citing(quote: str, answer: str) -> Callable[[Any, Any], dict[str, Any]]:
    """A fake LLM that cites ``quote`` from whichever source label contains it."""

    def respond(messages: Any, schema: Any) -> dict[str, Any]:
        prompt = "\n".join(m.content for m in messages)
        blocks = re.findall(r'<source id="(S\d)"[^>]*>(.*?)</source>', prompt, flags=re.S)
        label = next(source_id for source_id, body in blocks if quote in body)
        return {
            "answerable": True,
            "answer": answer,
            "citations": [{"source_id": label, "quote": quote}],
        }

    return respond


@asynccontextmanager
async def running_app(
    database_url: str, redis_url: str, tmp_path: Path, **overrides: Any
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    settings = make_settings(
        database_url=database_url,
        redis_url=redis_url,
        storage_root=tmp_path / "storage",
        alembic_config=REPO_ROOT / "alembic.ini",
        vector_top_k=5,
        lexical_top_k=5,
        fusion_top_k=5,
        rerank_top_k=3,
        **({"query_log_flush_seconds": 0.05, "redis_retry_after_seconds": 0.0} | overrides),
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield app, client


def container(app: FastAPI) -> AppContainer:
    value = app.state.container
    assert isinstance(value, AppContainer)
    return value


def fake_llm(app: FastAPI) -> FakeLLMProvider:
    llm = container(app).providers.llm
    assert isinstance(llm, FakeLLMProvider)
    return llm


def fake_cosine(a: str, b: str) -> float:
    embed = FakeEmbeddingProvider(dim=EMBEDDING_DIM).embed_sync
    u, v = embed(a), embed(b)
    return sum(x * y for x, y in zip(u, v, strict=True)) / math.sqrt(
        sum(x * x for x in u) * sum(y * y for y in v)
    )


@pytest.fixture
async def sessions(isolated_database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(isolated_database_url, pool_size=2)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest.fixture
async def seeded(sessions: async_sessionmaker[AsyncSession]) -> Seeded:
    embed = FakeEmbeddingProvider(dim=EMBEDDING_DIM).embed_sync
    return await seed(sessions, [(t, embed(t)) for t in TEXTS], filename="kanun.md")


async def ask(
    client: httpx.AsyncClient,
    question: str,
    collection_id: uuid.UUID,
    *,
    mode: str = "hybrid",
    headers: dict[str, str] | None = None,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    response = await client.post(
        "/v1/query",
        json={
            "question": question,
            "collection_id": str(collection_id),
            "mode": mode,
            "bypass_cache": bypass_cache,
        },
        headers=headers or {},
    )
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


# ------------------------------------------------------------------------------ L1 / L2 hits


async def test_exact_hit_skips_retrieval_and_the_llm(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, redis_url, tmp_path) as (app, api):
        fake_llm(app).enqueue(leave_answer())
        first = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert (first["cache_status"], first["guardrail_verdict"]) == ("MISS", "PASSED")

        # Same question after normalisation: case, whitespace, trailing punctuation.
        again = await ask(
            api, "  yıllık ÜCRETLİ izin   süresi en az kaç gün ?? ", seeded.collection_id
        )
        assert again["cache_status"] == "EXACT_HIT"
        assert again["answer"] == first["answer"]
        assert again["citations"] == first["citations"]
        assert again["llm_called"] is False
        assert again["usage"] is None
        assert again["est_cost_usd"] == "0"
        assert "retrieval" not in again["timings"]
        assert "embed" not in again["timings"]  # L1 is checked before the embedding
        assert len(fake_llm(app).calls) == 1


async def test_paraphrase_is_a_semantic_hit_and_embeds_once(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    paraphrase = "Yıllık ücretli izin süresi en az kaç gündür"
    similarity = fake_cosine(LEAVE_QUESTION, paraphrase)
    threshold = 0.7
    assert similarity >= threshold
    async with running_app(
        isolated_database_url,
        redis_url,
        tmp_path,
        cache_similarity_threshold=threshold,
        cache_semantic_mode="on",
    ) as (app, api):
        fake_llm(app).enqueue(leave_answer())
        await ask(api, LEAVE_QUESTION, seeded.collection_id)
        hit = await ask(api, paraphrase, seeded.collection_id)
        assert hit["cache_status"] == "SEMANTIC_HIT"
        assert hit["cache_similarity"] == pytest.approx(similarity, abs=1e-3)
        assert hit["llm_called"] is False
        assert "embed" in hit["timings"]  # embedded once, for L2
        assert "retrieval" not in hit["timings"]
        assert len(fake_llm(app).calls) == 1


@pytest.mark.parametrize(
    ("cached", "asked", "quote", "answer"),
    [
        (
            "Şirketin 2023 yılı geliri ne kadardır?",
            "Şirketin 2024 yılı geliri ne kadardır?",
            "2023 yılı geliri 120 milyon TL",
            "2023 geliri 120 milyon TL'dir.",
        ),
        (
            "Madde 17 neyi düzenler?",
            "Madde 18 neyi düzenler?",
            "Madde 17 bildirim sürelerini düzenler",
            "Madde 17 bildirim sürelerini düzenler.",
        ),
    ],
    ids=["year", "article"],
)
async def test_different_numbers_are_never_a_semantic_hit(
    isolated_database_url: str,
    redis_url: str,
    tmp_path: Path,
    seeded: Seeded,
    cached: str,
    asked: str,
    quote: str,
    answer: str,
) -> None:
    # Similar enough that similarity alone would hit: only the number signature decides.
    threshold = 0.5
    assert fake_cosine(cached, asked) >= threshold
    async with running_app(
        isolated_database_url,
        redis_url,
        tmp_path,
        cache_similarity_threshold=threshold,
        cache_semantic_mode="on",
    ) as (app, api):
        llm = fake_llm(app)
        llm.set_responder(answer_citing(quote, answer))
        first = await ask(api, cached, seeded.collection_id)
        assert (first["cache_status"], first["guardrail_verdict"]) == ("MISS", "PASSED")
        second = await ask(api, asked, seeded.collection_id)
        assert second["cache_status"] == "MISS"
        assert len(llm.calls) == 2


async def test_shadow_mode_logs_the_would_be_hit_and_answers_fresh(
    isolated_database_url: str,
    redis_url: str,
    tmp_path: Path,
    seeded: Seeded,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    paraphrase = "Yıllık ücretli izin süresi en az kaç gündür"
    async with running_app(
        isolated_database_url, redis_url, tmp_path, cache_similarity_threshold=0.7
    ) as (app, api):  # CACHE_SEMANTIC_MODE defaults to shadow
        llm = fake_llm(app)
        llm.set_responder(lambda m, s: leave_answer())
        await ask(api, LEAVE_QUESTION, seeded.collection_id)
        fresh = await ask(api, paraphrase, seeded.collection_id)
        assert fresh["cache_status"] == "MISS"
        assert fresh["llm_called"] is True
        assert len(llm.calls) == 2
        rows = await wait_for_rows(sessions, 2)
        metrics = (await api.get("/v1/metrics", params={"window": "1h"})).json()
    by_text = {r["query_text"]: r for r in rows}  # one batch may share created_at
    shadow = by_text[paraphrase]
    assert shadow["semantic_mode"] == "shadow"
    assert shadow["semantic_would_hit"] is True
    assert shadow["semantic_signature_match"] is True
    assert shadow["semantic_nearest_similarity"] == pytest.approx(
        fake_cosine(LEAVE_QUESTION, paraphrase), abs=1e-3
    )
    assert shadow["semantic_matched_query"] == LEAVE_QUESTION
    assert by_text[LEAVE_QUESTION]["semantic_would_hit"] is False  # empty cache
    cache = metrics["cache"]
    assert (cache["shadow_lookups"], cache["shadow_would_hits"]) == (2, 1)
    assert cache["shadow_hit_rate"] == 0.5
    assert cache["semantic_hits"] == 0


async def test_shadow_mode_counts_what_the_signature_blocked(
    isolated_database_url: str,
    redis_url: str,
    tmp_path: Path,
    seeded: Seeded,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    cached, asked = "Madde 17 neyi düzenler?", "Madde 18 neyi düzenler?"
    async with running_app(
        isolated_database_url, redis_url, tmp_path, cache_similarity_threshold=0.5
    ) as (app, api):
        fake_llm(app).set_responder(
            answer_citing(
                "Madde 17 bildirim sürelerini düzenler", "Madde 17 bildirim sürelerini düzenler."
            )
        )
        await ask(api, cached, seeded.collection_id)
        await ask(api, asked, seeded.collection_id)
        rows = await wait_for_rows(sessions, 2)
        metrics = (await api.get("/v1/metrics", params={"window": "1h"})).json()
    row = {r["query_text"]: r for r in rows}[asked]
    assert row["semantic_would_hit"] is False
    assert row["semantic_signature_match"] is False
    assert row["semantic_nearest_similarity"] >= 0.5
    assert metrics["cache"]["signature_blocked"] == 1


async def test_english_question_does_not_hit_a_turkish_answer(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(
        isolated_database_url,
        redis_url,
        tmp_path,
        cache_similarity_threshold=0.01,
        cache_semantic_mode="on",
    ) as (app, api):
        llm = fake_llm(app)
        llm.set_responder(answer_citing("on dört günden az olamaz", "En az on dört gündür."))
        await ask(api, LEAVE_QUESTION, seeded.collection_id)
        english = await ask(api, "What is the minimum annual paid leave?", seeded.collection_id)
        assert english["cache_status"] == "MISS"


async def test_bypass_neither_reads_nor_writes(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, redis_url, tmp_path) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        first = await ask(api, LEAVE_QUESTION, seeded.collection_id, bypass_cache=True)
        assert first["cache_status"] == "BYPASS"
        second = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert second["cache_status"] == "MISS"  # the bypassed answer was not written
        third = await ask(api, LEAVE_QUESTION, seeded.collection_id, bypass_cache=True)
        assert third["cache_status"] == "BYPASS"


async def test_refusals_are_not_cached(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, redis_url, tmp_path) as (app, api):
        llm = fake_llm(app)
        llm.set_responder(
            lambda m, s: {"answerable": False, "answer": "Bilmiyorum.", "citations": []}
        )
        first = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert first["guardrail_verdict"] == "NOT_ANSWERABLE"
        second = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert second["cache_status"] == "MISS"
        assert len(llm.calls) == 2


# ---------------------------------------------------------------------------- invalidation


async def test_new_document_in_the_collection_invalidates_the_cache(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, redis_url, tmp_path) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == "MISS"
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == (
            "EXACT_HIT"
        )

        upload = await api.post(
            f"/v1/collections/{seeded.collection_id}/documents",
            files={
                "file": (
                    "ek.md",
                    markdown("Ek", "Yıllık izin süresi toplu sözleşme ile artırılabilir."),
                    "text/markdown",
                )
            },
        )
        assert upload.status_code == 202, upload.text
        async with ingestion_env(isolated_database_url, tmp_path) as env:
            processed = await env.worker(worker_id="w").run_until_idle(anyio.Event())
        assert processed == 1

        after = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert after["cache_status"] == "MISS"  # a new generation: the old entry is unreachable
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == (
            "EXACT_HIT"
        )


async def test_deleting_a_document_invalidates_the_cache(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    extra = await seed_document(isolated_database_url, seeded.collection_id)
    async with running_app(isolated_database_url, redis_url, tmp_path) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == (
            "EXACT_HIT"
        )
        deleted = await api.delete(f"/v1/documents/{extra}")
        assert deleted.status_code == 204, deleted.text
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == "MISS"


async def seed_document(database_url: str, collection_id: uuid.UUID) -> uuid.UUID:
    """A second READY document without chunks (deleting it bumps corpus_version)."""
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as conn:
            value = await conn.scalar(
                text(
                    "INSERT INTO documents (collection_id, filename, mime_type, storage_uri, "
                    "content_sha256, status) VALUES (:c, 'ikinci.md', 'text/markdown', "
                    "'local://missing', :sha, 'READY') RETURNING id"
                ),
                {"c": collection_id, "sha": uuid.uuid4().hex * 2},
            )
    finally:
        await engine.dispose()
    assert isinstance(value, uuid.UUID)
    return value


async def test_a_different_model_does_not_see_cached_answers(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, redis_url, tmp_path) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == (
            "EXACT_HIT"
        )
    async with running_app(isolated_database_url, redis_url, tmp_path, llm_model="fake-llm-v2") as (
        app,
        api,
    ):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == "MISS"
    async with running_app(
        isolated_database_url, redis_url, tmp_path, prompt_version="v1", reranker_revision="x"
    ) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        assert (await ask(api, LEAVE_QUESTION, seeded.collection_id))["cache_status"] == "MISS"


# --------------------------------------------------------------------------- Redis failures


async def test_redis_database_other_than_0_disables_only_l2(
    isolated_database_url: str, redis_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    # The Query Engine refuses FT.CREATE outside db 0. That is configuration, not an outage:
    # L2 is off, but L1 (and the rate limiter) keep using Redis; the circuit stays closed.
    db1 = redis_url.rsplit("/", 1)[0] + "/1"
    async with running_app(
        isolated_database_url, db1, tmp_path, cache_semantic_mode="on", redis_retry_after_seconds=60
    ) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        assert app.state.container.circuit.available
        first = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        second = await ask(api, LEAVE_QUESTION, seeded.collection_id)
        assert (first["cache_status"], second["cache_status"]) == ("MISS", "EXACT_HIT")
        assert app.state.container.circuit.available


async def test_queries_keep_working_without_redis(
    isolated_database_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, DEAD_REDIS, tmp_path) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        for _ in range(2):
            response = await api.post(
                "/v1/query",
                json={"question": LEAVE_QUESTION, "collection_id": str(seeded.collection_id)},
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["guardrail_verdict"] == "PASSED"
            assert body["cache_status"] == "MISS"  # a Redis failure is a miss, never an error
            assert response.headers["x-ratelimit-mode"] == "degraded"


async def test_rate_limit_falls_back_to_the_process_when_redis_is_down(
    isolated_database_url: str, tmp_path: Path, seeded: Seeded
) -> None:
    async with running_app(isolated_database_url, DEAD_REDIS, tmp_path, rate_limit_requests=2) as (
        _,
        api,
    ):
        statuses = [(await api.get("/v1/collections")).status_code for _ in range(3)]
        assert statuses == [200, 200, 429]


# ------------------------------------------------------------------------------- security


async def test_rate_limit_returns_429_with_retry_after(
    isolated_database_url: str, redis_url: str, tmp_path: Path
) -> None:
    async with running_app(
        isolated_database_url,
        redis_url,
        tmp_path,
        rate_limit_requests=3,
        rate_limit_window_seconds=60,
        api_keys="rate-key-" + uuid.uuid4().hex,  # a fresh client id for this test
    ) as (app, api):
        key = container(app).settings.api_key_set[0]
        responses = [await api.get("/v1/collections", headers={"X-API-Key": key}) for _ in range(4)]
        assert [r.status_code for r in responses] == [200, 200, 200, 429]
        limited = responses[-1]
        assert 1 <= int(limited.headers["retry-after"]) <= 60
        assert limited.json()["error"]["code"] == "rate_limited"
        assert responses[0].headers["x-ratelimit-remaining"] == "2"
        # Probes are exempt: no key, no quota.
        for _ in range(5):
            assert (await api.get("/health")).status_code == 200


async def test_api_keys_and_the_admin_key(
    isolated_database_url: str, redis_url: str, tmp_path: Path
) -> None:
    async with running_app(
        isolated_database_url,
        redis_url,
        tmp_path,
        api_keys="client-1,client-2",
        admin_api_keys="admin-1",
    ) as (_, api):
        assert (await api.get("/v1/collections")).status_code == 401
        wrong = await api.get("/v1/collections", headers={"X-API-Key": "nope"})
        assert wrong.status_code == 401
        assert wrong.json()["error"]["code"] == "unauthorized"
        ok = await api.get("/v1/collections", headers={"X-API-Key": "client-2"})
        assert ok.status_code == 200
        assert (await api.get("/health")).status_code == 200
        assert (await api.get("/ready")).status_code == 200
        client_on_admin = await api.get("/v1/metrics", headers={"X-API-Key": "client-1"})
        assert client_on_admin.status_code == 401
        admin = await api.get("/v1/metrics", headers={"X-API-Key": "admin-1"})
        assert admin.status_code == 200, admin.text


@pytest.mark.parametrize("environment", ["staging", "prod"])
async def test_production_like_environments_refuse_to_start_without_keys(
    isolated_database_url: str, redis_url: str, tmp_path: Path, environment: str
) -> None:
    with pytest.raises(RuntimeError, match="API_KEYS must be set"):
        async with running_app(isolated_database_url, redis_url, tmp_path, environment=environment):
            pass


async def test_hash_mode_without_a_key_refuses_to_start(
    isolated_database_url: str, redis_url: str, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="QUERY_LOG_HASH_KEY"):
        async with running_app(isolated_database_url, redis_url, tmp_path, query_log_mode="hash"):
            pass


# ------------------------------------------------------------------- query_logs and metrics


async def wait_for_rows(
    sessions: async_sessionmaker[AsyncSession], n: int, wait_seconds: float = 5.0
) -> list[Any]:
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while True:
        async with sessions() as session:
            rows = list(
                (await session.execute(text("SELECT * FROM query_logs ORDER BY created_at")))
                .mappings()
                .all()
            )
        if len(rows) >= n or asyncio.get_running_loop().time() > deadline:
            return rows
        await asyncio.sleep(0.05)


@pytest.mark.parametrize("mode", ["full", "hash", "off"])
async def test_query_log_row_is_written_in_the_background(
    isolated_database_url: str,
    redis_url: str,
    tmp_path: Path,
    seeded: Seeded,
    sessions: async_sessionmaker[AsyncSession],
    mode: str,
) -> None:
    async with running_app(
        isolated_database_url,
        redis_url,
        tmp_path,
        query_log_mode=mode,
        query_log_hash_key="secret" if mode == "hash" else None,
    ) as (app, api):
        fake_llm(app).set_responder(lambda m, s: leave_answer())
        await ask(api, LEAVE_QUESTION, seeded.collection_id, headers={"X-Request-ID": "r-1"})
        await ask(api, LEAVE_QUESTION, seeded.collection_id)
        rows = await wait_for_rows(sessions, 2)
    first, second = rows
    assert first["request_id"] == "r-1"
    assert (first["cache_status"], second["cache_status"]) == ("MISS", "EXACT_HIT")
    assert first["llm_ms"] is not None
    assert second["llm_ms"] is None
    assert first["timings"]["total"] == pytest.approx(first["total_ms"], abs=0.01)
    assert first["est_cost_usd"] == 0  # fake provider: local, free
    assert first["query_language"] == "tr"
    assert first["answer_fingerprint"]
    assert first["corpus_version"] == 0  # seed() inserts without bumping the generation
    expected_text = {"full": LEAVE_QUESTION, "hash": None, "off": None}[mode]
    assert first["query_text"] == expected_text
    assert (first["query_hash"] is not None) == (mode == "hash")


async def test_metrics_percentiles_match_known_data(
    isolated_database_url: str,
    redis_url: str,
    tmp_path: Path,
    seeded: Seeded,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    # 100 rows: total_ms 1..100; 10 exact hits, 20 semantic hits, 60 misses, 10 blocked inputs.
    async with sessions() as session, session.begin():
        for i in range(1, 101):
            status, verdict, decision = "MISS", "PASSED", "pass"
            if i <= 10:
                status = "EXACT_HIT"
            elif i <= 30:
                status = "SEMANTIC_HIT"
            elif i > 90:
                status, verdict, decision = "BYPASS", "BLOCKED_INPUT", "blocked_injection"
            await session.execute(
                text(
                    "INSERT INTO query_logs (request_id, collection_id, total_ms, llm_ms, "
                    "cache_status, guardrail_verdict, guard_decision, retrieval_mode, "
                    "est_cost_usd) VALUES (:r, :c, :t, :llm, CAST(:s AS cache_status), :v, "
                    ":d, 'hybrid_rerank', :cost)"
                ),
                {
                    "r": f"r{i}",
                    "c": seeded.collection_id,
                    "t": float(i),
                    "llm": float(i) / 2 if status == "MISS" else None,
                    "s": status,
                    "v": verdict,
                    "d": decision,
                    "cost": 0.001 if status == "MISS" else 0,
                },
            )
        # Outside the window, and another collection: neither may count.
        await session.execute(
            text(
                "INSERT INTO query_logs (request_id, total_ms, cache_status, guardrail_verdict, "
                "retrieval_mode, created_at) VALUES ('old', 9999, 'MISS', 'PASSED', 'vector', "
                "now() - interval '2 hours')"
            )
        )
    async with running_app(isolated_database_url, redis_url, tmp_path) as (_, api):
        response = await api.get(
            "/v1/metrics", params={"window": "1h", "collection_id": str(seeded.collection_id)}
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["queries"] == 100
    total = body["latency_ms"]["total_ms"]
    # Linear interpolation (numpy's default) on 1..100: rank (n - 1) * p.
    assert total == {"p50": 50.5, "p95": 95.05, "p99": 99.01}
    llm_values = sorted(i / 2 for i in range(31, 91))
    assert body["latency_ms"]["llm_ms"]["p50"] == pytest.approx(
        (llm_values[29] + llm_values[30]) / 2
    )
    cache = body["cache"]
    assert (cache["exact_hits"], cache["semantic_hits"], cache["misses"]) == (10, 20, 60)
    assert cache["exact_hit_rate"] == pytest.approx(10 / 90, abs=1e-4)
    assert cache["semantic_hit_rate"] == pytest.approx(20 / 90, abs=1e-4)
    assert body["refusal_rate"] == {"BLOCKED_INPUT": 0.1}
    assert body["guardrail_blocks"] == {"BLOCKED_INPUT:blocked_injection": 10}
    assert body["cost"]["total_usd"] == "0.060000"
    assert body["cost"]["llm_calls"] == 60
    assert body["log_writer"]["dropped"] == 0
