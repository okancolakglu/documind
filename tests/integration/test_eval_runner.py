"""The eval runner end to end with fake providers: report contents and database cleanup."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import evals.runner as runner
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from tests.integration.conftest import PostgresInfo


async def _eval_databases(postgres: PostgresInfo) -> list[str]:
    engine = create_async_engine(postgres.url("postgres"))
    try:
        async with engine.connect() as conn:
            rows = await conn.execute(
                text("SELECT datname FROM pg_database WHERE datname LIKE 'documind_eval_%'")
            )
            return [r[0] for r in rows]
    finally:
        await engine.dispose()


def test_fake_run_writes_a_complete_report_and_drops_its_database(
    postgres: PostgresInfo, tmp_path: Path
) -> None:
    out = tmp_path / "report"
    code = runner.main(
        [
            "--fake",
            "--lexical-match",
            "any,all",
            "--lexical-weights",
            "1,0.5",
            "--rerank-matrix",
            "--database-url",
            postgres.url("postgres"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    variants = list(report["results"])
    assert variants[0] == "any"  # the main run comes first
    assert set(variants) == {"any", "any, lexical weight 0.5", "all", "all, lexical weight 0.5"}
    assert set(report["results"]["any"]) == {"vector", "hybrid", "hybrid_rerank"}
    for variant in variants[1:]:  # lexical settings cannot change vector: not run again
        assert set(report["results"][variant]) == {"hybrid", "hybrid_rerank"}
    recall = report["results"]["any"]["hybrid"]["candidate_recall"]["groups"]["overall"]["all"]
    assert {"fused@20", "fused@30"} <= set(recall)  # past the production cut of 20
    main = report["results"]["any"]["hybrid_rerank"]
    assert main["groups"]["overall"]["all"]["n"] == 20  # answerable questions only
    assert {"category", "tag"} <= set(main["groups"])
    assert "parametric_leak" in main["groups"]["tag"]
    assert len(main["top_rerank"]["per_question"]) == 25  # unanswerable ones included
    assert len(report["rerank_matrix"]) == 4  # fake x {256, 512} x {20, 30}
    assert sum(report["ingest"]["chunks"].values()) > 300
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Worst 5" in summary
    assert asyncio.run(_eval_databases(postgres)) == []


def test_pr_gate_run_uses_the_small_embedding_and_no_reranker(
    postgres: PostgresInfo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_reranker(*args: object, **kwargs: object) -> None:
        msg = "the PR gate must not load a cross-encoder"
        raise AssertionError(msg)

    monkeypatch.setattr(runner, "build_reranker", no_reranker)
    out = tmp_path / "report"
    code = runner.main(
        [
            "--fake",
            "--embedding",
            "minilm",
            "--configs",
            "vector,hybrid",
            "--database-url",
            postgres.url("postgres"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["meta"]["embedding_name"] == "minilm"
    assert report["meta"]["default_reranker"] is None
    assert set(report["results"]["any"]) == {"vector", "hybrid"}


def test_database_is_dropped_when_the_run_fails(
    postgres: PostgresInfo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken_ingest(*args: object, **kwargs: object) -> None:
        msg = "ingestion exploded"
        raise RuntimeError(msg)

    monkeypatch.setattr(runner, "ingest_corpus", broken_ingest)
    with pytest.raises(RuntimeError, match="ingestion exploded"):
        runner.main(["--fake", "--database-url", postgres.url("postgres"), "--out", str(tmp_path)])
    assert asyncio.run(_eval_databases(postgres)) == []


def test_keep_db_keeps_it(
    postgres: PostgresInfo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken_ingest(*args: object, **kwargs: object) -> None:
        raise RuntimeError("stop early")

    monkeypatch.setattr(runner, "ingest_corpus", broken_ingest)
    with pytest.raises(RuntimeError):
        runner.main(
            [
                "--fake",
                "--keep-db",
                "--database-url",
                postgres.url("postgres"),
                "--out",
                str(tmp_path),
            ]
        )
    kept = asyncio.run(_eval_databases(postgres))
    assert len(kept) == 1
    engine_url = postgres.url("postgres")

    async def drop() -> None:
        engine = create_async_engine(engine_url, isolation_level="AUTOCOMMIT")
        async with engine.connect() as conn:
            await conn.execute(text(f'DROP DATABASE "{kept[0]}" WITH (FORCE)'))
        await engine.dispose()

    asyncio.run(drop())
