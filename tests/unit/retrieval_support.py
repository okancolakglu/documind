"""Test doubles for retrieval unit tests."""

from __future__ import annotations

import uuid

from documind.domain.entities import ChunkHit

_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-000000000000")
DOC = uuid.uuid5(_NAMESPACE, "doc")


def cid(name: str) -> uuid.UUID:
    """Stable chunk id for a readable name."""
    return uuid.uuid5(_NAMESPACE, name)


def hit(name: str, score: float = 0.0, content: str | None = None) -> ChunkHit:
    return ChunkHit(
        chunk_id=cid(name),
        document_id=DOC,
        chunk_index=0,
        content=content if content is not None else name,
        section_path=None,
        page_start=1,
        page_end=1,
        score=score,
    )
