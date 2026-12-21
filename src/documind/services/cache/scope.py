"""The generation a cached answer belongs to, and the answer fingerprint (ADR-0006).

Every field is part of the L1 key and an L2 tag, so an entry is only ever found by a request with
the same collection, corpus generation, answer pipeline, retrieval mode and question language.
Nothing is deleted on a change: old entries stop matching and expire by TTL.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass

from documind.core.config import Settings
from documind.domain.entities import RetrievalMode
from documind.domain.language import QueryLanguage

FINGERPRINT_CHARS = 16


@dataclass(frozen=True, slots=True)
class CacheScope:
    collection_id: uuid.UUID
    corpus_version: int
    fingerprint: str
    mode: RetrievalMode
    language: QueryLanguage

    def tags(self) -> dict[str, str]:
        """Tag values: alphanumerics and ``_`` only, so no RediSearch escaping is needed."""
        return {
            "coll": self.collection_id.hex,
            "cv": str(self.corpus_version),
            "fp": self.fingerprint,
            "mode": self.mode.value,
            "lang": self.language,
        }

    def key_prefix(self) -> str:
        t = self.tags()
        return ":".join((t["coll"], t["cv"], t["fp"], t["mode"], t["lang"]))


def fingerprint_parts(settings: Settings) -> dict[str, str]:
    """What produced an answer. A change to any part makes every cached answer unreachable.

    Ollama tags are mutable (a re-pull of ``qwen3.5:4b`` may bring new weights); the tag, not the
    digest, is part of the fingerprint. Bump ``PROMPT_VERSION`` after such a re-pull.
    """
    parts = {
        "llm": f"{settings.llm_provider.value}/{settings.resolved_llm_model}",
        "reranker": f"{settings.reranker_provider.value}/{settings.reranker_identity}",
        "embedding": (
            f"{settings.embedding_provider.value}/{settings.embedding_model}"
            f"@{settings.embedding_revision or 'unpinned'}"
        ),
        "prompt": settings.prompt_version,
    }
    # Only when on, so the default keeps every existing fingerprint (and cached answer).
    if settings.numeric_repair_number_words_hint:
        parts["numeric_repair_hint"] = "number-words"
    return parts


def answer_fingerprint(settings: Settings) -> str:
    canonical = "\n".join(f"{k}={v}" for k, v in sorted(fingerprint_parts(settings).items()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:FINGERPRINT_CHARS]


@dataclass(frozen=True, slots=True)
class CacheHit:
    payload: str  # the encoded answer (rag_orchestrator.encode_answer)
    similarity: float | None = None  # L2 only: cosine similarity to the cached question
    cached_question: str | None = None  # L2 only


@dataclass(frozen=True, slots=True)
class SemanticLookup:
    """What an L2 lookup found, for serving (``hit``) and for shadow-mode logging.

    ``nearest_*`` describe the closest cached question in the same scope, whatever its
    signature; ``signature_match`` says whether that neighbour has the query's signature. A
    neighbour above the threshold with a different signature is a false hit the signature
    prevented (``Madde 17`` / ``Madde 18``)."""

    hit: CacheHit | None
    nearest_similarity: float | None = None
    nearest_question: str | None = None
    signature_match: bool | None = None
