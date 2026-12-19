"""/ready against real Postgres and Redis, with the real lifespan."""

from __future__ import annotations

import asyncio

import httpx
from alembic import command
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from documind.main import create_app
from tests.conftest import make_settings
from tests.integration.conftest import HEAD_REVISION, REPO_ROOT, alembic_config


async def _get_ready(database_url: str, redis_url: str) -> httpx.Response:
    app = create_app(
        make_settings(
            database_url=database_url,
            redis_url=redis_url,
            readiness_timeout_seconds=3,
            alembic_config=REPO_ROOT / "alembic.ini",
        )
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/ready")


async def _alembic(url: str, action: str, target: str) -> None:
    # Alembic's env.py calls asyncio.run(), so it must run outside this test's event loop.
    await asyncio.to_thread(getattr(command, action), alembic_config(url), target)


async def _execute(url: str, sql: str) -> None:
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(sql))
    finally:
        await engine.dispose()


async def test_ready_is_200_with_current_schema(migrated_database_url: str, redis_url: str) -> None:
    response = await _get_ready(migrated_database_url, redis_url)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert set(body["checks"]) == {"postgres", "pgvector", "schema", "redis"}
    assert body["checks"]["schema"]["details"] == {
        "expected": HEAD_REVISION,
        "found": HEAD_REVISION,
    }


async def test_ready_is_503_after_downgrade_to_base(
    fresh_database_url: str, redis_url: str
) -> None:
    await _alembic(fresh_database_url, "upgrade", "head")
    await _alembic(fresh_database_url, "downgrade", "base")

    response = await _get_ready(fresh_database_url, redis_url)
    assert response.status_code == 503
    schema = response.json()["checks"]["schema"]
    assert schema["ok"] is False
    assert schema["error"] == "no schema revision recorded; run migrations"
    assert schema["details"] == {"expected": HEAD_REVISION, "found": None}


async def test_ready_is_503_with_unknown_revision_in_db(
    fresh_database_url: str, redis_url: str
) -> None:
    # Exactly the situation from Phase 1: a database owned by another project (or a newer
    # release) whose alembic_version does not match the code.
    await _alembic(fresh_database_url, "upgrade", "head")
    await _execute(fresh_database_url, "UPDATE alembic_version SET version_num = 'deadbeef'")

    response = await _get_ready(fresh_database_url, redis_url)
    assert response.status_code == 503
    schema = response.json()["checks"]["schema"]
    assert schema["error"] == "schema revision mismatch"
    assert schema["details"] == {"expected": HEAD_REVISION, "found": "deadbeef"}
    # Everything else is fine: only the schema check fails the endpoint.
    others = {k: v["ok"] for k, v in response.json()["checks"].items() if k != "schema"}
    assert others == {"postgres": True, "pgvector": True, "redis": True}


async def test_ready_is_503_when_database_was_never_migrated(
    fresh_database_url: str, redis_url: str
) -> None:
    response = await _get_ready(fresh_database_url, redis_url)
    assert response.status_code == 503
    checks = response.json()["checks"]
    assert checks["postgres"]["ok"] is True
    assert checks["pgvector"]["error"] == "pgvector extension is not installed"
    assert checks["pgvector"]["details"] == {"version": None, "required": ">=0.8"}
    assert checks["schema"]["error"] == "alembic_version table not found; run migrations"
    assert checks["schema"]["details"] == {"expected": HEAD_REVISION, "found": None}
    assert checks["redis"]["ok"] is True


async def test_ready_is_503_when_redis_is_unreachable(migrated_database_url: str) -> None:
    response = await _get_ready(migrated_database_url, "redis://127.0.0.1:1/0")
    assert response.status_code == 503
    assert response.json()["checks"]["redis"]["ok"] is False
