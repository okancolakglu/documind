"""``bypass_cache`` needs an admin key; an admin key is also a client key (ADR-0015 addendum)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from documind.api.deps import get_container, get_orchestrator
from documind.main import create_app
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.services.query import build_orchestrator
from documind.services.security.api_keys import ApiKeyVerifier
from tests.conftest import make_settings
from tests.unit.query_support import COLLECTION, TR_HIT, StubCatalog, StubRetriever, ranked

ANSWER = {
    "answerable": True,
    "answer": "Yirmi dört hafta.",
    "citations": [{"source_id": "S1", "quote": "toplam yirmidört haftalık süre"}],
}


class AllowAll:
    async def hit(self, client: str) -> SimpleNamespace:
        return SimpleNamespace(
            allowed=True, limit=60, remaining=59, degraded=False, retry_after_seconds=0
        )


@pytest.fixture
def llm() -> FakeLLMProvider:
    return FakeLLMProvider(responder=lambda messages, schema: ANSWER)


@pytest.fixture
async def api(llm: FakeLLMProvider) -> AsyncIterator[Callable[[str, str], httpx.AsyncClient]]:
    clients: list[httpx.AsyncClient] = []

    def make(api_keys: str, admin_keys: str) -> httpx.AsyncClient:
        settings = make_settings()
        app: FastAPI = create_app(settings)
        orchestrator = build_orchestrator(
            settings,
            retriever=StubRetriever(ranked([TR_HIT], [0.9])),
            llm=llm,
            embeddings=FakeEmbeddingProvider(dim=16),
            catalog=StubCatalog(),
        )
        container = SimpleNamespace(
            api_keys=ApiKeyVerifier([k for k in api_keys.split(",") if k]),
            admin_keys=ApiKeyVerifier([k for k in admin_keys.split(",") if k]),
            rate_limiter=AllowAll(),
        )
        app.dependency_overrides[get_orchestrator] = lambda: orchestrator
        app.dependency_overrides[get_container] = lambda: container
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()


def _query(bypass: bool) -> dict[str, Any]:
    return {"question": "Doğum izni kaç hafta?", "collection_id": str(COLLECTION)} | (
        {"bypass_cache": True} if bypass else {}
    )


async def test_a_client_key_cannot_bypass_the_cache(
    api: Callable[[str, str], httpx.AsyncClient], llm: FakeLLMProvider
) -> None:
    client = api("client-1", "admin-1")
    refused = await client.post("/v1/query", json=_query(True), headers={"X-API-Key": "client-1"})
    assert refused.status_code == 403
    assert refused.json()["error"] == {
        "code": "forbidden",
        "message": "bypass_cache requires an admin key",
        "request_id": refused.json()["error"]["request_id"],
    }
    assert llm.calls == []  # refused before retrieval or the LLM
    cached = await client.post("/v1/query", json=_query(False), headers={"X-API-Key": "client-1"})
    assert cached.status_code == 200, cached.text


async def test_an_admin_key_may_bypass_and_is_a_client_key(
    api: Callable[[str, str], httpx.AsyncClient],
) -> None:
    client = api("client-1", "admin-1")
    response = await client.post("/v1/query", json=_query(True), headers={"X-API-Key": "admin-1"})
    assert response.status_code == 200, response.text
    assert response.json()["cache_status"] == "BYPASS"
    plain = await client.post("/v1/query", json=_query(False), headers={"X-API-Key": "admin-1"})
    assert plain.status_code == 200


async def test_client_keys_stay_rejected_on_metrics(
    api: Callable[[str, str], httpx.AsyncClient],
) -> None:
    client = api("client-1", "admin-1")
    response = await client.get("/v1/metrics", headers={"X-API-Key": "client-1"})
    assert response.status_code == 401


async def test_wrong_keys_are_still_unauthorized(
    api: Callable[[str, str], httpx.AsyncClient],
) -> None:
    client = api("client-1", "admin-1")
    response = await client.post("/v1/query", json=_query(True), headers={"X-API-Key": "nope"})
    assert response.status_code == 401


async def test_with_auth_off_bypass_is_allowed(
    api: Callable[[str, str], httpx.AsyncClient],
) -> None:
    client = api("", "")
    response = await client.post("/v1/query", json=_query(True))
    assert response.status_code == 200, response.text
    assert response.json()["cache_status"] == "BYPASS"
