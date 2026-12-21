"""Local embeddings with sentence-transformers (default model BAAI/bge-m3).

The model is loaded once, when the factory builds the provider during the API lifespan or worker
startup. Encoding is CPU/GPU bound, so it runs in a worker thread. A CapacityLimiter(1)
serialises calls, because one model instance is not meant for concurrent encode calls and
parallel calls would only fight over the same cores.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anyio
import anyio.to_thread

from documind.core.errors import EmbeddingDimensionError, ProviderError
from documind.providers.embeddings._common import ensure_dimensions
from documind.providers.model_loading import cuda_load_kwargs


class SentenceTransformerEmbeddingProvider:
    def __init__(
        self,
        model_name: str,
        *,
        dim: int,
        batch_size: int,
        device: str,
        max_seq_length: int | None = None,
        revision: str | None = None,
        cuda_fp16: bool = False,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            msg = "sentence-transformers is not installed; install the 'ml' extra"
            raise ProviderError(msg) from exc
        # float16 on CUDA when asked (half the VRAM, faster), loaded straight onto the GPU;
        # CPU keeps the checkpoint dtype.
        fp16 = cuda_fp16 and device.split(":", 1)[0] == "cuda"
        self._model: Any = SentenceTransformer(
            model_name,
            device=device,
            revision=revision,
            model_kwargs=cuda_load_kwargs(device, torch.float16) if fp16 else None,
        )
        if max_seq_length is not None:
            # Activation memory grows with the longest input in a batch; the cap bounds it.
            current = int(getattr(self._model, "max_seq_length", None) or max_seq_length)
            self._model.max_seq_length = min(current, max_seq_length)
        # sentence-transformers >= 6 renamed the method; the old name only warns.
        get_dimension = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        actual = get_dimension()
        if actual != dim:
            msg = f"{model_name} produces {actual}-dimensional embeddings but EMBEDDING_DIM={dim}"
            raise EmbeddingDimensionError(msg)
        self._model_name = model_name
        self._dim = dim
        self._batch_size = batch_size
        self._limiter = anyio.CapacityLimiter(1)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = await anyio.to_thread.run_sync(self._encode, list(texts), limiter=self._limiter)
        return ensure_dimensions(
            vectors, expected_dim=self._dim, expected_count=len(texts), model=self._model_name
        )

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        array = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        result: list[list[float]] = array.astype(float).tolist()
        return result
