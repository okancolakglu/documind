"""Shared ``from_pretrained`` arguments for the local sentence-transformers models."""

from __future__ import annotations

from typing import Any


def cuda_load_kwargs(device: str, dtype: Any) -> dict[str, Any]:
    """``from_pretrained`` arguments that put the weights straight onto ``device``.

    ``device_map`` (needs ``accelerate``) materialises each tensor on the GPU instead of
    building the whole model in host RAM first and moving it: measured on the host API
    with bge-m3 + gte, the lowest free RAM during start-up drops by ~1.7 GB and the
    resident RAM by ~1 GB, with bit-identical embeddings and scores. ``use_kernels=False``
    keeps transformers from fetching unpinned Hub kernels, which ``device_map`` would
    otherwise try (288 Hub requests, start-up 14 s -> 59 s, and different code on Linux).
    """
    return {"dtype": dtype, "device_map": device, "use_kernels": False}
