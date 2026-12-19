from __future__ import annotations

import json
import math

import httpx
import pytest

from documind.core.errors import EmbeddingDimensionError, ProviderError
from documind.providers.embeddings import http as http_module
from documind.providers.embeddings.http import OllamaEmbeddingProvider, OpenAIEmbeddingProvider
from documind.providers.tokenizers.counters import WhitespaceCounter


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(_: float) -> None:
        return None

    monkeypatch.setattr(http_module.asyncio, "sleep", instant)


async def test_openai_sends_dimensions_batches_and_reorders_by_index() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert request.headers["authorization"] == "Bearer sk-test"
        n = len(body["input"])
        data = [{"index": i, "embedding": [float(i), 1.0, 0.0]} for i in reversed(range(n))]
        return httpx.Response(200, json={"data": data})

    provider = OpenAIEmbeddingProvider(
        "text-embedding-3-small",
        dim=3,
        api_key="sk-test",
        base_url="https://api.example/v1",
        batch_size=2,
        timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )
    vectors = await provider.embed_documents(["a", "b", "c"])
    await provider.aclose()
    assert [len(r["input"]) for r in requests] == [2, 1]  # type: ignore[arg-type]
    assert all(r["dimensions"] == 3 for r in requests)
    assert vectors == [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]


async def test_wrong_dimension_is_a_clear_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    provider = OpenAIEmbeddingProvider(
        "m",
        dim=1024,
        api_key="k",
        base_url="https://x",
        batch_size=8,
        timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingDimensionError, match="1024"):
        await provider.embed_documents(["a"])


async def test_retries_on_429_then_succeeds_and_gives_up_on_400() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]]})

    provider = OllamaEmbeddingProvider(
        "bge-m3",
        dim=2,
        base_url="http://ollama:11434",
        batch_size=8,
        timeout_seconds=5,
        transport=httpx.MockTransport(handler),
    )
    [vector] = await provider.embed_documents(["merhaba"])
    assert calls == 3
    assert vector == pytest.approx([0.6, 0.8])  # L2-normalised: cosine == inner product
    assert math.isclose(sum(v * v for v in vector), 1.0)

    failing = OllamaEmbeddingProvider(
        "bge-m3",
        dim=2,
        base_url="http://o",
        batch_size=8,
        timeout_seconds=5,
        transport=httpx.MockTransport(lambda _: httpx.Response(400)),
    )
    with pytest.raises(ProviderError, match="HTTP 400"):
        await failing.embed_query("x")


def test_whitespace_counter() -> None:
    assert WhitespaceCounter().count("  İş  Kanunu\nmadde ") == 3
