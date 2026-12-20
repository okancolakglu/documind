"""Ports (ADR-0007): the only interfaces services depend on.

Concrete adapters live in ``documind.providers`` and are selected in ``providers/factory.py``.
``runtime_checkable`` lets tests assert conformance with ``isinstance``. That check only looks at
member names; signatures are verified statically by mypy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

from documind.domain.entities import ChatMessage, LLMResult


class SchemaModel(Protocol):
    """Structural type of a structured-output schema.

    Pydantic models satisfy it, yet the domain stays free of any library import.
    """

    @classmethod
    def model_validate_json(cls, json_data: str, /) -> Self: ...

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]: ...


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    async def generate_structured[T: SchemaModel](
        self, messages: Sequence[ChatMessage], schema: type[T]
    ) -> LLMResult[T]:
        """Generate an output validated against ``schema`` using the vendor's native
        structured-output mechanism."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one raw relevance score (a logit) per passage, in input order.

        Callers apply a sigmoid when they need a value in [0, 1] (evidence gate, ADR-0005).
        """
        ...


@runtime_checkable
class FileStorage(Protocol):
    async def put(self, key: str, data: bytes) -> str:
        """Store ``data`` under ``key`` and return its storage URI."""
        ...

    async def put_file(self, key: str, source: Path) -> str:
        """Move the file at ``source`` into storage under ``key`` and return its URI.

        Used for uploads, so a large file is never held in memory. ``source`` is consumed.
        """
        ...

    async def get(self, uri: str) -> bytes: ...

    async def delete(self, uri: str) -> None: ...


@runtime_checkable
class InjectionClassifier(Protocol):
    """Optional second opinion for the input guard (ADR-0005). Off by default."""

    @property
    def model_name(self) -> str: ...

    async def injection_probability(self, text: str) -> float:
        """Probability in [0, 1] that ``text`` is a prompt-injection attempt."""
        ...


@runtime_checkable
class TokenCounter(Protocol):
    """Counts tokens for chunk sizing. An approximation of the embedding model's tokenizer
    (ADR-0003)."""

    @property
    def name(self) -> str: ...

    def count(self, text: str) -> int: ...
