"""``POST /v1/query`` without infrastructure: the orchestrator dependency is replaced."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from documind.api.deps import get_orchestrator
from documind.api.security import require_cache_bypass_permission, require_client
from documind.main import create_app
from documind.providers.embeddings.fake import FakeEmbeddingProvider
from documind.providers.llm.fake import FakeLLMProvider
from documind.services.query import build_orchestrator
from tests.conftest import make_settings
from tests.unit.query_support import COLLECTION, TR_HIT, StubCatalog, StubRetriever, ranked


@pytest.fixture
def llm() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
async def client(llm: FakeLLMProvider) -> AsyncIterator[httpx.AsyncClient]:
    settings = make_settings(max_query_chars=100)
    app: FastAPI = create_app(settings)
    orchestrator = build_orchestrator(
        settings,
        retriever=StubRetriever(ranked([TR_HIT], [0.9])),
        llm=llm,
        embeddings=FakeEmbeddingProvider(dim=16),
        catalog=StubCatalog(),
    )
    app.dependency_overrides[get_orchestrator] = lambda: orchestrator
    app.dependency_overrides[require_client] = lambda: "test-client"
    # Auth is stubbed here; the bypass permission itself is covered by test_cache_bypass_auth.
    app.dependency_overrides[require_cache_bypass_permission] = lambda: None
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_query_response_shape(client: httpx.AsyncClient, llm: FakeLLMProvider) -> None:
    llm.enqueue(
        {
            "answerable": True,
            "answer": "Yirmi dört hafta.",
            "citations": [{"source_id": "S1", "quote": "toplam yirmidört haftalık süre"}],
        }
    )
    response = await client.post(
        "/v1/query",
        json={"question": "Doğum izni kaç hafta?", "collection_id": str(COLLECTION)},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        "answer",
        "answerable",
        "citations",
        "cache_status",
        "cache_similarity",
        "guardrail_verdict",
        "guard_decision",
        "retrieval_mode",
        "top_rerank_score",
        "dropped_citations",
        "unsupported_numbers",
        "numeric_repair_attempted",
        "llm_called",
        "timings",
        "usage",
        "est_cost_usd",
        "request_id",
    }
    assert body["citations"][0] == {
        "source_id": "S1",
        "chunk_id": str(TR_HIT.chunk_id),
        "document_id": str(TR_HIT.document_id),
        "document_name": "is_kanunu_4857.pdf",
        "page_start": 27,
        "page_end": 27,
        "section_path": "Madde 74",
        "quote": "toplam yirmidört haftalık süre",
    }
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    )
    assert body["request_id"] == response.headers["x-request-id"]


async def test_too_long_question_is_a_blocked_answer_not_a_validation_error(
    client: httpx.AsyncClient, llm: FakeLLMProvider
) -> None:
    response = await client.post(
        "/v1/query", json={"question": "x" * 101, "collection_id": str(COLLECTION)}
    )
    assert response.status_code == 200
    assert response.json()["guard_decision"] == "too_long"
    assert llm.calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "", "collection_id": str(COLLECTION)},
        {"question": "q", "collection_id": "not-a-uuid"},
        {"question": "q", "collection_id": str(COLLECTION), "mode": "magic"},
    ],
)
async def test_invalid_requests_are_422(
    client: httpx.AsyncClient, payload: dict[str, object]
) -> None:
    response = await client.post("/v1/query", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
