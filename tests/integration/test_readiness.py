"""/ready against real Postgres and Redis, with the real lifespan."""

from __future__ import annotations

import httpx

from documind.main import create_app
from tests.conftest import make_settings


async def _get_ready(database_url: str, redis_url: str) -> httpx.Response:
    app = create_app(
        make_settings(database_url=database_url, redis_url=redis_url, readiness_timeout_seconds=3)
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/ready")


async def test_ready_is_200_with_real_dependencies(
    migrated_database_url: str, redis_url: str
) -> None:
    response = await _get_ready(migrated_database_url, redis_url)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert set(body["checks"]) == {"postgres", "pgvector", "redis"}


async def test_ready_is_503_when_pgvector_is_missing(
    fresh_database_url: str, redis_url: str
) -> None:
    # Database reachable but not migrated: Postgres is ok, the pgvector extension is not.
    response = await _get_ready(fresh_database_url, redis_url)
    assert response.status_code == 503
    checks = response.json()["checks"]
    assert checks["postgres"]["ok"] is True
    assert checks["pgvector"] == {
        "ok": False,
        "latency_ms": checks["pgvector"]["latency_ms"],
        "error": "DependencyUnavailableError",
    }
    assert checks["redis"]["ok"] is True


async def test_ready_is_503_when_redis_is_unreachable(migrated_database_url: str) -> None:
    response = await _get_ready(migrated_database_url, "redis://127.0.0.1:1/0")
    assert response.status_code == 503
    assert response.json()["checks"]["redis"]["ok"] is False
