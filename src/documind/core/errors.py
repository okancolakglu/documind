"""Application error hierarchy.

Every error has a stable machine-readable ``code``. The API layer maps error classes to HTTP
status codes (``documind.api.errors``); nothing below the API knows about HTTP.
"""

from __future__ import annotations

from typing import ClassVar


class DocuMindError(Exception):
    """Base class for all expected application errors."""

    code: ClassVar[str] = "documind_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(DocuMindError):
    code = "not_found"


class ConflictError(DocuMindError):
    code = "conflict"


class InvalidInputError(DocuMindError):
    code = "invalid_input"


class InvalidStorageKeyError(InvalidInputError):
    """A storage key or URI that is malformed or points outside the storage root."""

    code = "invalid_storage_key"


class DependencyUnavailableError(DocuMindError):
    """A required dependency (database, cache, model) is not reachable or not ready."""

    code = "dependency_unavailable"


class ProviderError(DocuMindError):
    """An external provider (LLM, embeddings, reranker) failed."""

    code = "provider_error"


class LLMSchemaError(ProviderError):
    """The LLM output did not validate against the requested schema."""

    code = "llm_schema_invalid"


class UnsupportedMediaTypeError(InvalidInputError):
    """The upload is not an accepted type, or its extension, MIME type and content disagree."""

    code = "unsupported_media_type"


class PayloadTooLargeError(InvalidInputError):
    code = "payload_too_large"


class EmbeddingDimensionError(ProviderError):
    """An embedding model produced vectors of a different size than EMBEDDING_DIM."""

    code = "embedding_dimension_mismatch"


class PermanentIngestionError(DocuMindError):
    """An ingestion failure that retrying cannot fix (corrupt, encrypted or text-less file)."""

    code = "ingestion_failed"


class LeaseLostError(DocuMindError):
    """This worker no longer owns the job (lease expired and reclaimed, or the job was deleted).

    Its results must be discarded (fencing, ADR-0001)."""

    code = "lease_lost"
