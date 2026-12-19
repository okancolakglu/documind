"""Phase 2 acceptance: real 30+ page public PDFs become READY with correct pages and headings.

Needs ``uv run python scripts/download_corpus.py``; skipped when the files are absent.
Run with ``uv run pytest -m corpus -s`` to see the sample chunks.
"""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from pathlib import Path

import anyio
import pytest

from documind.providers.tokenizers.counters import tiktoken_counter
from tests.integration.conftest import REPO_ROOT
from tests.integration.ingestion_support import Env, ingestion_env

CORPUS = Path(os.environ.get("CORPUS_DIR", REPO_ROOT / "data" / "corpus"))
IS_KANUNU = CORPUS / "is_kanunu_4857.pdf"
NIST = CORPUS / "nist_csf_2_0.pdf"

pytestmark = [
    pytest.mark.corpus,
    pytest.mark.skipif(
        not (IS_KANUNU.exists() and NIST.exists()),
        reason="corpus PDFs not downloaded (scripts/download_corpus.py)",
    ),
]


@pytest.fixture
async def env(isolated_database_url: str, tmp_path: Path) -> AsyncIterator[Env]:
    async with ingestion_env(isolated_database_url, tmp_path) as environment:
        yield environment


async def _ingest(env: Env, name: str, ts_config: str, path: Path) -> tuple[object, float]:
    collection = await env.collections().create(name=name, ts_config=ts_config)
    outcome = await env.upload(collection.id, path.name, await anyio.Path(path).read_bytes())
    pipeline = env.pipeline(tokenizer=tiktoken_counter("cl100k_base"), target_tokens=450)
    started = time.perf_counter()
    assert await env.worker(pipeline, worker_id="corpus").run_once() is True
    return outcome.document.id, time.perf_counter() - started


async def test_real_pdfs_become_ready_with_pages_and_headings(env: Env) -> None:
    kanun_id, kanun_s = await _ingest(env, "mevzuat", "turkish", IS_KANUNU)
    nist_id, nist_s = await _ingest(env, "nist", "english", NIST)

    for document_id, pages in ((kanun_id, 55), (nist_id, 32)):
        row = (
            await env.rows(
                "SELECT status::text, page_count, chunk_count, error_message "
                "FROM documents WHERE id = :id",
                id=document_id,
            )
        )[0]
        assert tuple(row[:2]) == ("READY", pages), row
        assert row.chunk_count > 20
        bounds = (
            await env.rows(
                "SELECT min(page_start), max(page_end), "
                "count(*) FILTER (WHERE section_path IS NULL), max(token_count) "
                "FROM chunks WHERE document_id = :id",
                id=document_id,
            )
        )[0]
        assert bounds[0] == 1
        assert bounds[1] <= pages
        assert bounds[3] <= 450 * 1.2  # targets, measured with the same tokenizer

    sections = {
        r[0]
        for r in await env.rows(
            "SELECT section_path FROM chunks WHERE document_id = :id", id=kanun_id
        )
    }
    # Structural markers: the article number is the last level of every article's chunks.
    assert "BİRİNCİ BÖLÜM > Genel Hükümler > Amaç ve kapsam > Madde 1" in sections
    articles = {s.rsplit(" > ", 1)[-1] for s in sections if s}
    assert {f"Madde {n}" for n in range(1, 122)} <= articles
    assert {"Ek Madde 1", "Geçici Madde 1", "Geçici Madde 12"} <= articles
    # A footnote reference ("uzaktan çalışma⁵") no longer hides the article's heading.
    assert any(
        s and s.endswith("Çağrı üzerine çalışma ve uzaktan çalışma > Madde 14") for s in sections
    )
    # Regression: the front page's "Key : Value" rows are not headings.
    first_page = await env.rows(
        "SELECT DISTINCT section_path FROM chunks WHERE document_id = :id AND page_start = 1",
        id=kanun_id,
    )
    assert {r[0] for r in first_page} <= {
        "İŞ KANUNU",
        "BİRİNCİ BÖLÜM > Genel Hükümler > Amaç ve kapsam > Madde 1",
        "BİRİNCİ BÖLÜM > Genel Hükümler > Tanımlar > Madde 2",
    }
    assert not any("Kanun Numarası" in (s or "") or "Kabul Tarihi" in (s or "") for s in sections)
    assert any(
        s and s.startswith("İKİNCİ BÖLÜM > İş Sözleşmesi, Türleri ve Feshi") for s in sections
    )

    # The same three chunks shown in the Phase 2 report, found by their opening text.
    samples = []
    for opening in (
        "Madde 1 - Bu Kanunun amacı",
        "Madde 6 - İşyeri veya",
        "f) İşletmenin ortalama",
    ):
        rows = await env.rows(
            "SELECT section_path, page_start, page_end, content FROM chunks "
            "WHERE document_id = :id AND position(:opening in content) > 0 "
            "ORDER BY position(:opening in content), chunk_index LIMIT 1",
            id=kanun_id,
            opening=opening,
        )
        assert rows, opening
        samples.append(rows[0])
    stats = await env.rows(
        "SELECT d.filename, d.page_count, d.chunk_count, round(avg(c.token_count)) "
        "FROM documents d JOIN chunks c ON c.document_id = d.id GROUP BY 1, 2, 3 ORDER BY 1"
    )
    print(
        f"\n[corpus] İş Kanunu processed in {kanun_s:.1f}s, "
        f"NIST CSF 2.0 in {nist_s:.1f}s (fake embeddings)"
    )
    for filename, page_count, chunk_count, avg_tokens in stats:
        print(f"  {filename}: pages={page_count} chunks={chunk_count} avg_tokens={avg_tokens}")
    for section_path, start, end, content in samples:
        flat = " ".join(content.split())
        print(
            f"  ---\n  section_path: {section_path}\n  pages: {start}-{end}\n  text: {flat[:150]}"
        )
