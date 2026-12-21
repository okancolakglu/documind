"""Cross-encoder reranker (sentence-transformers ``CrossEncoder``); model choice in ADR-0012.

A cross-encoder reads query and passage together, so it scores relevance far better than the
bi-encoder used for retrieval, at a cost linear in the number of candidates. That is why it
only sees the fused top-N (ADR-0004, ADR-0012).

* The model is loaded once, when the provider is built (lifespan / worker start).
* ``max_length`` caps query + passage tokens; longer passages are truncated from the end.
* Inference runs in a worker thread behind ``CapacityLimiter(RERANK_CONCURRENCY)``. Concurrent
  requests queue instead of oversubscribing the CPU, where torch already uses every core.
* On CPU the weights are always loaded in float32. Some checkpoints ship float16 weights
  (gte-multilingual-reranker-base); CPU kernels for float16 are much slower, so honouring
  the checkpoint dtype would distort the latency comparison in ADR-0012.
* The port returns **raw logits** (``activation_fn=Identity``); the retriever applies one
  sigmoid, so the evidence gate always works on the same [0, 1] scale (ADR-0005).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anyio
import anyio.to_thread

from documind.core.errors import ProviderError
from documind.providers.model_loading import cuda_load_kwargs


def model_kwargs(device: str, cpu_dtype: Any, cuda_dtype: Any = None) -> dict[str, Any] | None:
    """Force ``cpu_dtype`` on CPU and ``cuda_dtype`` (if given, e.g. float16) on CUDA,
    loaded straight onto the GPU; otherwise keep the checkpoint's own dtype."""
    kind = device.split(":", 1)[0]
    if kind == "cpu":
        return {"dtype": cpu_dtype}
    if kind == "cuda" and cuda_dtype is not None:
        return cuda_load_kwargs(device, cuda_dtype)
    return None


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        *,
        max_length: int,
        batch_size: int,
        device: str,
        concurrency: int,
        revision: str | None = None,
        trust_remote_code: bool = False,
        cuda_fp16: bool = False,
    ) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            msg = "sentence-transformers is not installed; install the 'ml' extra"
            raise ProviderError(msg) from exc
        self._model: Any = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            revision=revision,
            trust_remote_code=trust_remote_code,
            model_kwargs=model_kwargs(device, torch.float32, torch.float16 if cuda_fp16 else None),
        )
        self._identity: Any = torch.nn.Identity()
        self._model_name = model_name
        self._batch_size = batch_size
        self._limiter = anyio.CapacityLimiter(concurrency)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _predict(self, query: str, passages: Sequence[str]) -> list[float]:
        scores = self._model.predict(
            [(query, passage) for passage in passages],
            batch_size=self._batch_size,
            activation_fn=self._identity,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return await anyio.to_thread.run_sync(
            self._predict, query, list(passages), limiter=self._limiter
        )
