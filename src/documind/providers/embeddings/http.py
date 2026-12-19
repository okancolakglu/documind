"""HTTP embedding adapters: OpenAI and Ollama (plain httpx, no vendor SDK; ADR-0007)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import httpx

from documind.core.errors import ProviderError
from documind.providers.embeddings._common import batched, ensure_dimensions, l2_normalize

_RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


async def _post_json(
    client: httpx.AsyncClient, url: str, payload: dict[str, Any], *, attempts: int = 4
) -> dict[str, Any]:
    delay = 1.0
    for attempt in range(1, attempts + 1):
        try:
            response = await client.post(url, json=payload)
        except httpx.TransportError as exc:
            if attempt == attempts:
                msg = f"embedding request to {url} failed: {type(exc).__name__}"
                raise ProviderError(msg) from exc
        else:
            if response.status_code < 400:
                body: dict[str, Any] = response.json()
                return body
            if response.status_code not in _RETRYABLE or attempt == attempts:
                msg = f"embedding request to {url} failed with HTTP {response.status_code}"
                raise ProviderError(msg)
            retry_after = response.headers.get("retry-after", "")
            if retry_after.replace(".", "", 1).isdigit():
                delay = max(delay, float(retry_after))
        await asyncio.sleep(delay)
        delay = min(delay * 2, 30.0)
    raise AssertionError("unreachable")  # pragma: no cover


class OpenAIEmbeddingProvider:
    """OpenAI embeddings. ``dimensions`` asks text-embedding-3-* models for EMBEDDING_DIM."""

    def __init__(
        self,
        model_name: str,
        *,
        dim: int,
        api_key: str,
        base_url: str,
        batch_size: int,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model_name = model_name
        self._dim = dim
        self._batch_size = batch_size
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
            transport=transport,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, self._batch_size):
            body = await _post_json(
                self._client,
                "/embeddings",
                {
                    "model": self._model_name,
                    "input": list(batch),
                    "dimensions": self._dim,
                    "encoding_format": "float",
                },
            )
            data = sorted(body.get("data", []), key=lambda item: item["index"])
            vectors += ensure_dimensions(
                [item["embedding"] for item in data],
                expected_dim=self._dim,
                expected_count=len(batch),
                model=self._model_name,
            )
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def aclose(self) -> None:
        await self._client.aclose()


class OllamaEmbeddingProvider:
    """Ollama ``/api/embed``. Vectors are L2-normalised client-side, which keeps them consistent
    with the other providers."""

    def __init__(
        self,
        model_name: str,
        *,
        dim: int,
        base_url: str,
        batch_size: int,
        timeout_seconds: float,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._model_name = model_name
        self._dim = dim
        self._batch_size = batch_size
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds, transport=transport
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, self._batch_size):
            body = await _post_json(
                self._client, "/api/embed", {"model": self._model_name, "input": list(batch)}
            )
            checked = ensure_dimensions(
                body.get("embeddings", []),
                expected_dim=self._dim,
                expected_count=len(batch),
                model=self._model_name,
            )
            vectors += [l2_normalize(v) for v in checked]
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    async def aclose(self) -> None:
        await self._client.aclose()
