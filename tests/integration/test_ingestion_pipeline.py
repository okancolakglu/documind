"""Upload → worker → READY through the real API, plus swap, rollback and Turkish search."""

from __future__ import annotations

import unicodedata
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy.exc import IntegrityError

from documind.core.errors import NotFoundError
from documind.domain.entities import ChunkDraft, ParsedDocument
from documind.domain.text import fold_case
from documind.main import create_app
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.services.ingestion.chunker import ChunkingRules, chunk_document
from documind.workers.ingestion_worker import main as worker_main
from tests.conftest import make_settings
from tests.integration.conftest import EMBEDDING_DIM, REPO_ROOT, alembic_config
from tests.integration.ingestion_support import Env, ingestion_env, markdown
from tests.support.pdf_fixtures import Item, build_pdf, heading


@pytest.fixture
async def env(isolated_database_url: str, tmp_path: Path) -> AsyncIterator[Env]:
    async with ingestion_env(isolated_database_url, tmp_path) as environment:
        yield environment


@pytest.fixture
async def api(
    isolated_database_url: str, redis_url: str, tmp_path: Path, env: Env
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(
        make_settings(
            database_url=isolated_database_url,
            redis_url=redis_url,
            storage_root=tmp_path / "storage",  # the same directory the test worker reads
            tokenizer="whitespace",
            alembic_config=REPO_ROOT / "alembic.ini",
            max_upload_mb=1,
        )
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


def pdf_document() -> bytes:
    body = "İşçi ve işveren arasındaki ilişkiler bu bölümde düzenlenir. Ilık ışık, çağrı ve şüphe."
    return build_pdf(
        [
            [
                heading("İŞ REHBERİ", 20),
                heading("Birinci Bölüm", 15),
                Item(body),
                Item(body + " Bildirim yapılır ve"),
            ],
            [Item("ihbar süresi işlemeye başlar."), heading("İkinci Bölüm", 15), Item(body)],
        ]
    )


async def upload(
    client: httpx.AsyncClient, collection_id: str, name: str, data: bytes, mime: str
) -> httpx.Response:
    return await client.post(
        f"/v1/collections/{collection_id}/documents", files={"file": (name, data, mime)}
    )


async def test_upload_worker_ready_end_to_end_through_the_api(
    api: httpx.AsyncClient, env: Env
) -> None:
    created = await api.post("/v1/collections", json={"name": "mevzuat", "ts_config": "turkish"})
    assert created.status_code == 201, created.text
    collection_id = created.json()["id"]
    assert (await api.post("/v1/collections", json={"name": "mevzuat"})).status_code == 409
    assert created.json()["structural_markers"] == [
        r"^madde\s+\d+",
        r"^(ek|geçici)\s+madde\s+\d+",
        r"^article\s+\d+",
    ]
    rejected = await api.post(
        "/v1/collections", json={"name": "x", "structural_markers": [r"^Madde\s+\d+"]}
    )
    assert rejected.status_code == 422
    assert "lower case" in rejected.json()["error"]["message"]
    disabled = await api.post("/v1/collections", json={"name": "y", "structural_markers": []})
    assert disabled.json()["structural_markers"] == []

    accepted = await upload(api, collection_id, "rehber.pdf", pdf_document(), "application/pdf")
    assert accepted.status_code == 202, accepted.text
    document_id = accepted.json()["document_id"]
    assert accepted.json()["status"] == "PENDING"

    pending = (await api.get(f"/v1/documents/{document_id}")).json()
    assert pending["latest_job"]["status"] == "QUEUED"

    assert await env.worker(worker_id="e2e").run_once() is True

    detail = (await api.get(f"/v1/documents/{document_id}")).json()
    assert detail["status"] == "READY"
    assert detail["version"] == 1
    assert detail["page_count"] == 2
    assert detail["chunk_count"] >= 1
    assert detail["error_message"] is None
    assert detail["latest_job"]["status"] == "SUCCEEDED"
    assert detail["latest_job"]["attempts"] == 1

    chunks = await env.rows(
        "SELECT section_path, page_start, page_end, content, search_text, embedding_model "
        "FROM chunks ORDER BY chunk_index"
    )
    assert chunks[0].section_path == "İŞ REHBERİ > Birinci Bölüm"
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)  # paragraph crosses the page break
    assert chunks[-1].section_path == "İŞ REHBERİ > İkinci Bölüm"
    assert "Ilık ışık, çağrı ve şüphe" in chunks[0].content
    assert "ılık ışık, çağrı ve şüphe" in chunks[0].search_text  # Turkish folding: I → ı
    assert chunks[0].embedding_model == "fake-hash-embedding"
    collections = (await api.get("/v1/collections")).json()
    assert collections["items"][0]["corpus_version"] == 1


async def test_upload_idempotency_names_and_validation(api: httpx.AsyncClient, env: Env) -> None:
    collection_id = (await api.post("/v1/collections", json={"name": "c"})).json()["id"]
    data = markdown("Başlık", "İçerik.")
    first = await upload(api, collection_id, "not.md", data, "text/markdown")
    assert first.status_code == 202

    again = await upload(api, collection_id, "not.md", data, "text/markdown")
    assert again.status_code == 200
    assert again.json()["document_id"] == first.json()["document_id"]

    # Same bytes under a different name: the (collection, sha256) constraint makes it the
    # same document, so the existing one is returned and no second job is queued.
    renamed = await upload(api, collection_id, "kopya.md", data, "text/markdown")
    assert renamed.status_code == 200
    assert renamed.json()["document_id"] == first.json()["document_id"]
    assert await env.scalar("SELECT count(*) FROM ingestion_jobs") == 1
    assert await env.scalar("SELECT filename FROM documents") == "not.md"

    nfd = unicodedata.normalize("NFD", "İşçi Özlük Dosyası.md")
    assert nfd != unicodedata.normalize("NFC", nfd)
    stored = await upload(api, collection_id, nfd, markdown("Özlük", "Metin."), "text/markdown")
    assert stored.status_code == 202
    detail = (await api.get(f"/v1/documents/{stored.json()['document_id']}")).json()
    assert detail["filename"] == "İşçi Özlük Dosyası.md"  # NFC

    fake = await upload(api, collection_id, "virus.pdf", b"MZ\x90\x00binary", "application/pdf")
    assert fake.status_code == 415
    assert fake.json()["error"]["code"] == "unsupported_media_type"
    too_big = await upload(api, collection_id, "big.md", b"a" * (2 * 1024 * 1024), "text/markdown")
    assert too_big.status_code == 413
    missing = await upload(
        api, "00000000-0000-0000-0000-000000000000", "x.md", b"# x", "text/markdown"
    )
    assert missing.status_code == 404
    assert await env.scalar("SELECT count(*) FROM documents") == 2


async def test_document_listing_is_keyset_paginated(api: httpx.AsyncClient) -> None:
    collection_id = (await api.post("/v1/collections", json={"name": "c"})).json()["id"]
    ids = [
        (
            await upload(api, collection_id, f"d{i}.md", markdown(f"D{i}", "x"), "text/markdown")
        ).json()["document_id"]
        for i in range(5)
    ]
    seen: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        params: dict[str, Any] = {"limit": 2} | ({"cursor": cursor} if cursor else {})
        page = (await api.get(f"/v1/collections/{collection_id}/documents", params=params)).json()
        seen += [d["id"] for d in page["items"]]
        pages += 1
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == ids
    assert pages == 3
    bad = await api.get(f"/v1/collections/{collection_id}/documents", params={"cursor": "%%%"})
    assert bad.status_code == 422


async def test_delete_cascades_chunks_and_bumps_corpus_version(
    api: httpx.AsyncClient, env: Env
) -> None:
    collection_id = (await api.post("/v1/collections", json={"name": "c"})).json()["id"]
    document_id = (
        await upload(api, collection_id, "a.md", markdown("A", "Metin."), "text/markdown")
    ).json()["document_id"]
    await env.worker(worker_id="w").run_once()
    blob_uri = await env.scalar("SELECT storage_uri FROM documents")
    assert await env.scalar("SELECT corpus_version FROM collections") == 1
    assert await env.scalar("SELECT count(*) FROM chunks") > 0

    assert (await api.delete(f"/v1/documents/{document_id}")).status_code == 204
    assert await env.scalar("SELECT count(*) FROM chunks") == 0
    assert await env.scalar("SELECT count(*) FROM ingestion_jobs") == 0
    assert await env.scalar("SELECT corpus_version FROM collections") == 2
    assert (await api.get(f"/v1/documents/{document_id}")).status_code == 404
    assert (await api.delete(f"/v1/documents/{document_id}")).status_code == 404
    with pytest.raises(NotFoundError):
        await env.storage.get(blob_uri)  # removed best-effort after the commit


async def _process_all(env: Env, **pipeline_overrides: Any) -> None:
    worker = env.worker(env.pipeline(**pipeline_overrides), worker_id="w")
    while await worker.run_once():
        pass


async def test_reupload_swaps_chunks_atomically_and_bumps_versions(
    env: Env, tmp_path: Path
) -> None:
    collection = await env.collections().create(name="c", ts_config="turkish")
    first = await env.upload(collection.id, "kural.md", markdown("Kural", "Eski sürüm metni."))
    await _process_all(env)
    old_uri = await env.scalar("SELECT storage_uri FROM documents")
    old_ids = {r[0] for r in await env.rows("SELECT id FROM chunks")}
    assert await env.scalar("SELECT corpus_version FROM collections") == 1

    second = await env.upload(collection.id, "kural.md", markdown("Kural", "Yeni sürüm metni."))
    assert second.created
    assert second.new_version
    assert second.document.id == first.document.id
    # Until the swap, the READY document keeps serving the old chunks.
    assert await env.scalar("SELECT status::text FROM documents") == "READY"
    assert {r[0] for r in await env.rows("SELECT id FROM chunks")} == old_ids

    await _process_all(env)
    contents = [r[0] for r in await env.rows("SELECT content FROM chunks")]
    assert contents
    assert all("Yeni" in c for c in contents)
    assert not ({r[0] for r in await env.rows("SELECT id FROM chunks")} & old_ids)
    assert await env.scalar("SELECT version FROM documents") == 2
    assert await env.scalar("SELECT corpus_version FROM collections") == 2
    # The superseded blob is deleted best-effort after the upload commit.
    assert old_uri != await env.scalar("SELECT storage_uri FROM documents")
    with pytest.raises(NotFoundError):
        await env.storage.get(old_uri)


async def test_failure_inside_the_swap_rolls_everything_back(env: Env) -> None:
    collection = await env.collections().create(name="c", ts_config="turkish")
    await env.upload(collection.id, "kural.md", markdown("Kural", "Eski sürüm metni."))
    await _process_all(env)
    before = await env.rows("SELECT id, content FROM chunks ORDER BY chunk_index")
    await env.upload(collection.id, "kural.md", markdown("Kural", "Yeni sürüm metni."))

    def broken_chunker(document: ParsedDocument, rules: ChunkingRules) -> list[ChunkDraft]:
        drafts = chunk_document(
            document,
            count_tokens=lambda t: len(t.split()),
            target_tokens=60,
            overlap_ratio=0.15,
            rules=rules,
        )
        # page_start = 0 violates ck_chunks_page_range, after the old chunks were deleted.
        return [*drafts, replace(drafts[0], index=len(drafts), page_start=0)]

    job = await env.worker(worker_id="w").claim()
    assert job is not None
    with pytest.raises(IntegrityError, match="ck_chunks_page_range"):
        await env.pipeline(chunker=broken_chunker).process(job)

    assert await env.rows("SELECT id, content FROM chunks ORDER BY chunk_index") == before
    assert await env.scalar("SELECT version FROM documents") == 1
    assert await env.scalar("SELECT status::text FROM documents") == "READY"
    assert await env.scalar("SELECT corpus_version FROM collections") == 1
    # The fenced job update was rolled back too, so the job is still ours to retry.
    assert tuple(
        (
            await env.rows(
                "SELECT status::text, locked_by FROM ingestion_jobs ORDER BY id DESC LIMIT 1"
            )
        )[0]
    ) == ("RUNNING", "w")


class UploadsMidway(FakeEmbeddingProvider):
    """Simulates a new version arriving while the worker is embedding the old one."""

    def __init__(self, env: Env, collection_id: Any) -> None:
        super().__init__(dim=EMBEDDING_DIM)
        self._env = env
        self._collection_id = collection_id
        self.fired = False

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not self.fired:
            self.fired = True
            await self._env.upload(
                self._collection_id, "kural.md", markdown("Kural", "Daha yeni metin.")
            )
        return await super().embed_documents(texts)


async def test_stale_content_is_not_swapped_in(env: Env) -> None:
    collection = await env.collections().create(name="c", ts_config="turkish")
    await env.upload(collection.id, "kural.md", markdown("Kural", "Eski metin."))
    await _process_all(env, embeddings=UploadsMidway(env, collection.id))
    contents = [r[0] for r in await env.rows("SELECT content FROM chunks")]
    assert contents
    assert all("Daha yeni" in c for c in contents)
    jobs = await env.rows("SELECT status::text FROM ingestion_jobs ORDER BY id")
    assert [j[0] for j in jobs] == ["SUCCEEDED", "SUCCEEDED"]  # the first was superseded
    assert await env.scalar("SELECT corpus_version FROM collections") == 1


TURKISH_DOC = "İzin IŞIK ılık"
QUERIES = ["izin", "İzin", "ışık", "IŞIK", "işik", "ılık", "ilik"]


async def test_turkish_case_folding_raw_postgres_vs_app_folded(env: Env) -> None:
    """ADR-0011: Postgres lower-cases with the database locale ("IŞIK" → "işik"), so the
    Turkish query "ışık" misses. Folding both sides in the application fixes it."""
    table: dict[tuple[str, str], dict[str, bool]] = {}
    for config, language in (("simple", "neutral"), ("turkish", "tr")):
        for mode in ("raw", "folded"):
            row: dict[str, bool] = {}
            for query in QUERIES:
                document = fold_case(TURKISH_DOC, language) if mode == "folded" else TURKISH_DOC
                q = fold_case(query, language) if mode == "folded" else query
                row[query] = await env.scalar(
                    "SELECT to_tsvector(CAST(:c AS regconfig), :d) "
                    "@@ plainto_tsquery(CAST(:c AS regconfig), :q)",
                    c=config,
                    d=document,
                    q=q,
                )
            table[(config, mode)] = row

    header = "| config | mode | " + " | ".join(QUERIES) + " |"
    lines = [header, "|" + "---|" * (len(QUERIES) + 2)]
    for (config, mode), row in table.items():
        lines.append(
            f"| {config} | {mode} | " + " | ".join("t" if row[q] else "f" for q in QUERIES) + " |"
        )
    print("\n" + "\n".join(lines))

    assert table[("simple", "raw")]["ışık"] is False  # the measured bug
    assert table[("turkish", "raw")]["ışık"] is False
    folded = table[("turkish", "folded")]
    assert all(folded[q] for q in ["izin", "İzin", "ışık", "IŞIK", "ılık"])
    assert folded["ilik"] is False  # ılık and ilik are different words in Turkish
    assert folded["işik"] is False

    # And through the real chunks.tsv column built by migration 0002.
    collection = await env.collections().create(name="tr", ts_config="turkish")
    await env.upload(collection.id, "t.md", markdown("Başlık", TURKISH_DOC))
    await _process_all(env)
    for query, expected in [("ışık", True), ("IŞIK", True), ("İzin", True), ("ilik", False)]:
        hit = await env.scalar(
            "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery(ts_config, :q)",
            q=fold_case(query, "tr"),
        )
        assert bool(hit) is expected, query


async def test_worker_refuses_to_start_on_an_old_schema(
    fresh_database_url: str, tmp_path: Path
) -> None:
    import asyncio

    from alembic import command

    await asyncio.to_thread(command.upgrade, alembic_config(fresh_database_url), "0001")
    async with ingestion_env(fresh_database_url, tmp_path) as env:
        await env.execute("INSERT INTO collections (name) VALUES ('c')")
        await env.execute(
            "INSERT INTO documents "
            "(collection_id, filename, mime_type, storage_uri, content_sha256) "
            "SELECT id, 'a.md', 'text/markdown', 'x', repeat('a', 64) FROM collections"
        )
        await env.execute("INSERT INTO ingestion_jobs (document_id) SELECT id FROM documents")

        settings = make_settings(
            database_url=fresh_database_url,
            alembic_config=REPO_ROOT / "alembic.ini",
            tokenizer="whitespace",
            storage_root=tmp_path / "storage",
        )
        assert await worker_main(settings) == 1
        row = (await env.rows("SELECT status::text, attempts FROM ingestion_jobs"))[0]
        assert tuple(row) == ("QUEUED", 0)  # nothing was claimed
