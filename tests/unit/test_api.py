"""API tests without any infrastructure: lifespan does not run, dependencies are overridden."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from documind.api.deps import get_readiness_service
from documind.core.errors import NotFoundError
from documind.core.logging import _HANDLER_MARKER
from documind.main import create_app
from documind.services.readiness import ReadinessCheckError, ReadinessService
from tests.conftest import make_settings

HEX32 = re.compile(r"^[0-9a-f]{32}$")


@pytest.fixture
def app() -> FastAPI:
    application = create_app(make_settings(log_json=True))

    async def crash() -> None:
        msg = "kaboom"
        raise RuntimeError(msg)

    async def missing() -> None:
        msg = "document 42 not found"
        raise NotFoundError(msg)

    application.add_api_route("/_test/crash", crash)
    application.add_api_route("/_test/missing", missing)
    return application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def stub_readiness(app: FastAPI, service: ReadinessService) -> None:
    app.dependency_overrides[get_readiness_service] = lambda: service


async def _ok() -> None:
    return None


async def _down() -> None:
    raise ConnectionRefusedError


# ------------------------------------------------------------------ health / ready


async def test_health_is_200_without_touching_dependencies(client: httpx.AsyncClient) -> None:
    # Lifespan has not run here: no engine and no Redis exist, yet liveness succeeds.
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_ready_200_when_all_checks_pass(app: FastAPI, client: httpx.AsyncClient) -> None:
    stub_readiness(app, ReadinessService({"postgres": _ok, "redis": _ok}, timeout_seconds=1))
    response = await client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert set(body["checks"]) == {"postgres", "redis"}
    assert all(check["ok"] for check in body["checks"].values())


async def test_ready_503_when_a_check_fails(app: FastAPI, client: httpx.AsyncClient) -> None:
    async def slow() -> None:
        await asyncio.sleep(5)

    stub_readiness(
        app,
        ReadinessService({"postgres": _ok, "redis": _down, "pgvector": slow}, timeout_seconds=0.1),
    )
    response = await client.get("/ready")
    assert response.status_code == 503
    checks = response.json()["checks"]
    assert checks["postgres"]["ok"] is True
    assert checks["redis"]["ok"] is False
    assert checks["redis"]["error"] == "ConnectionRefusedError"
    assert checks["pgvector"]["error"].startswith("timeout")


async def test_ready_without_lifespan_is_503_envelope(client: httpx.AsyncClient) -> None:
    response = await client.get("/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "dependency_unavailable"


# ------------------------------------------------------------------ request id


async def test_request_id_is_generated_when_missing(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert HEX32.fullmatch(response.headers["X-Request-ID"])


async def test_valid_request_id_is_propagated(client: httpx.AsyncClient) -> None:
    response = await client.get("/health", headers={"X-Request-ID": "trace-abc.123_X"})
    assert response.headers["X-Request-ID"] == "trace-abc.123_X"


@pytest.mark.parametrize(
    "bad_id",
    ["", "a" * 65, "has space", "<script>", "id;drop", "ünicode"],
)
async def test_invalid_request_id_is_replaced(client: httpx.AsyncClient, bad_id: str) -> None:
    # Raw bytes: httpx would refuse to encode non-ASCII str header values itself.
    response = await client.get("/health", headers=[(b"X-Request-ID", bad_id.encode("utf-8"))])
    returned = response.headers["X-Request-ID"]
    assert returned != bad_id
    assert HEX32.fullmatch(returned)


# ------------------------------------------------------------------ error envelope


async def test_domain_error_becomes_envelope_with_request_id(client: httpx.AsyncClient) -> None:
    response = await client.get("/_test/missing", headers={"X-Request-ID": "req-1"})
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "document 42 not found", "request_id": "req-1"}
    }
    assert response.headers["X-Request-ID"] == "req-1"


async def test_unknown_route_uses_envelope(client: httpx.AsyncClient) -> None:
    response = await client.get("/nope")
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["request_id"] == response.headers["X-Request-ID"]


async def test_unhandled_exception_returns_500_envelope_and_logs_traceback(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    response = await client.get("/_test/crash", headers={"X-Request-ID": "req-crash"})

    assert response.status_code == 500
    assert response.json() == {
        "error": {
            "code": "internal_error",
            "message": "Internal server error",
            "request_id": "req-crash",
        }
    }
    assert "kaboom" not in response.text  # internals never leak to the client
    assert response.headers["X-Request-ID"] == "req-crash"

    events = [r.msg for r in caplog.records if isinstance(r.msg, dict)]
    crash = next(e for e in events if e.get("event") == "unhandled_exception")
    assert isinstance(crash["exc_info"], RuntimeError)
    assert crash["request_id"] == "req-crash"
    access = next(e for e in events if e.get("event") == "http_request")
    assert access["status_code"] == 500


async def test_unhandled_exception_renders_traceback_without_locals(
    client: httpx.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    await client.get("/_test/crash")
    record = next(
        r
        for r in caplog.records
        if isinstance(r.msg, dict) and r.msg.get("event") == "unhandled_exception"
    )
    # Render the record exactly as production does, through our JSON handler.
    handler = next(h for h in logging.getLogger().handlers if getattr(h, _HANDLER_MARKER, False))
    payload = json.loads(handler.format(record))

    exception = payload["exception"][0]
    assert exception["exc_type"] == "RuntimeError"
    assert exception["exc_value"] == "kaboom"
    assert exception["frames"], "traceback frames must be logged"
    assert all("locals" not in frame for frame in exception["frames"])


async def test_ready_503_exposes_schema_mismatch_details(
    app: FastAPI, client: httpx.AsyncClient
) -> None:
    async def schema() -> None:
        raise ReadinessCheckError(
            "schema revision mismatch", {"expected": "0001", "found": "deadbeef"}
        )

    stub_readiness(app, ReadinessService({"postgres": _ok, "schema": schema}, timeout_seconds=1))
    response = await client.get("/ready")
    assert response.status_code == 503
    check = response.json()["checks"]["schema"]
    assert check["ok"] is False
    assert check["error"] == "schema revision mismatch"
    assert check["details"] == {"expected": "0001", "found": "deadbeef"}


def _paths(application: FastAPI) -> set[str]:
    return set(application.openapi()["paths"])


def test_search_debug_endpoint_exists_outside_production() -> None:
    assert "/v1/search" in _paths(create_app(make_settings(environment="dev")))


def test_search_debug_endpoint_is_not_registered_in_production() -> None:
    assert "/v1/search" not in _paths(create_app(make_settings(environment="prod")))


async def test_search_debug_endpoint_returns_404_in_production() -> None:
    application = create_app(make_settings(environment="prod"))
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/v1/search", params={"q": "x", "collection_id": "00000000-0000-0000-0000-000000000000"}
        )
    assert response.status_code == 404
