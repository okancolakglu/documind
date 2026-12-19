"""The hand-written migration must upgrade, downgrade cleanly and upgrade again."""

from __future__ import annotations

import asyncio
import io
from contextlib import redirect_stdout

from alembic import command
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from tests.integration.conftest import HEAD_REVISION, alembic_config

APP_TABLES = {"collections", "documents", "ingestion_jobs", "chunks", "query_logs", "eval_runs"}
APP_TYPES = {"document_status", "job_status", "cache_status"}


async def _snapshot(url: str) -> tuple[set[str], set[str], str | None]:
    engine = create_async_engine(url)
    try:
        async with engine.connect() as conn:
            tables = set(
                (
                    await conn.execute(
                        text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                    )
                ).scalars()
            )
            types = set(
                (
                    await conn.execute(
                        text(
                            "SELECT typname FROM pg_type t "
                            "JOIN pg_namespace n ON n.oid = t.typnamespace "
                            "WHERE n.nspname = 'public' AND t.typtype = 'e'"
                        )
                    )
                ).scalars()
            )
            version = None
            if "alembic_version" in tables:
                version = await conn.scalar(text("SELECT version_num FROM alembic_version"))
            return tables, types, version
    finally:
        await engine.dispose()


def snapshot(url: str) -> tuple[set[str], set[str], str | None]:
    return asyncio.run(_snapshot(url))


def test_upgrade_downgrade_upgrade(fresh_database_url: str) -> None:
    cfg = alembic_config(fresh_database_url)

    command.upgrade(cfg, "head")
    tables, types, version = snapshot(fresh_database_url)
    assert tables >= APP_TABLES
    assert types == APP_TYPES
    assert version == HEAD_REVISION

    command.downgrade(cfg, "-1")  # one step down: the newest downgrade is exercised
    assert snapshot(fresh_database_url)[2] != HEAD_REVISION
    command.upgrade(cfg, "head")

    command.downgrade(cfg, "base")
    tables, types, version = snapshot(fresh_database_url)
    assert tables.isdisjoint(APP_TABLES)
    assert types == set()
    assert version is None

    command.upgrade(cfg, "head")
    tables, types, version = snapshot(fresh_database_url)
    assert tables >= APP_TABLES
    assert types == APP_TYPES
    assert version == HEAD_REVISION


def test_offline_sql_is_reviewable(fresh_database_url: str) -> None:
    """`alembic upgrade head --sql` renders the DDL without touching a database."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        command.upgrade(alembic_config(fresh_database_url), "head", sql=True)
    sql = buffer.getvalue()
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "vector(1024)" in sql
    assert "GENERATED ALWAYS AS" in sql
    assert "WHERE status = 'QUEUED'" in sql
