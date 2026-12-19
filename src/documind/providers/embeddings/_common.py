"""Helpers shared by embedding adapters."""

from __future__ import annotations

import math
from collections.abc import Sequence

from documind.core.errors import EmbeddingDimensionError, ProviderError


def ensure_dimensions(
    vectors: Sequence[Sequence[float]], *, expected_dim: int, expected_count: int, model: str
) -> list[list[float]]:
    """Fail loudly instead of writing vectors of the wrong size into vector(EMBEDDING_DIM)."""
    if len(vectors) != expected_count:
        msg = f"{model} returned {len(vectors)} vectors for {expected_count} inputs"
        raise ProviderError(msg)
    for vector in vectors:
        if len(vector) != expected_dim:
            msg = (
                f"{model} produced {len(vector)}-dimensional embeddings but EMBEDDING_DIM is "
                f"{expected_dim}; change EMBEDDING_DIM (and migrate) or use a matching model"
            )
            raise EmbeddingDimensionError(msg)
    return [list(map(float, v)) for v in vectors]


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else list(vector)


def batched[T](items: Sequence[T], size: int) -> list[Sequence[T]]:
    return [items[i : i + size] for i in range(0, len(items), size)]
