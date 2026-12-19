"""Application settings: the single place where configuration is defined and validated."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# HNSW indexes on the pgvector `vector` type support at most 2000 dimensions.
HNSW_MAX_DIM = 2000


class Environment(StrEnum):
    DEV = "dev"
    TEST = "test"
    PROD = "prod"


class LLMProviderName(StrEnum):
    FAKE = "fake"
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class EmbeddingProviderName(StrEnum):
    FAKE = "fake"
    SENTENCE_TRANSFORMERS = "sentence_transformers"
    OPENAI = "openai"
    OLLAMA = "ollama"


class RerankerProviderName(StrEnum):
    FAKE = "fake"
    CROSS_ENCODER = "cross_encoder"


class StorageBackend(StrEnum):
    LOCAL = "local"


# Providers that bill per call and therefore need an API key.
PAID_LLM_PROVIDERS: frozenset[LLMProviderName] = frozenset(
    {LLMProviderName.OPENAI, LLMProviderName.ANTHROPIC, LLMProviderName.GEMINI}
)


class Settings(BaseSettings):
    """All runtime settings. Environment variable names are the upper-cased field names."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # --- Runtime -----------------------------------------------------------
    app_name: str = "documind"
    environment: Environment = Environment.DEV
    log_level: str = "INFO"
    log_json: bool = True

    # --- Infrastructure ----------------------------------------------------
    database_url: SecretStr = SecretStr(
        "postgresql+asyncpg://documind:documind@localhost:5432/documind"
    )
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    readiness_timeout_seconds: float = Field(default=2.0, gt=0)
    # Read once at startup to learn the Alembic head revision the code expects (ADR-0009).
    alembic_config: Path = Path("alembic.ini")

    # --- Providers ---------------------------------------------------------
    llm_provider: LLMProviderName = LLMProviderName.FAKE
    llm_model: str = "fake-llm"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    embedding_provider: EmbeddingProviderName = EmbeddingProviderName.FAKE
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = Field(default=1024, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_device: str = "cpu"
    # Pin a model commit for reproducible evals; None = whatever is cached / latest.
    embedding_revision: str | None = None
    # Hard cap on tokens per input. bge-m3 accepts 8192; chunks stay far below 1024, and the cap
    # keeps one oversized input from multiplying activation memory (ADR-0007).
    embedding_max_seq_length: int = Field(default=1024, ge=16)
    openai_base_url: str = "https://api.openai.com/v1"
    http_timeout_seconds: float = Field(default=60.0, gt=0)
    # Chunk sizing tokenizer: "tiktoken:<encoding>" or "whitespace". It only approximates the
    # embedding model's own tokenizer (ADR-0003).
    tokenizer: str = Field(
        default="tiktoken:cl100k_base", pattern=r"^(tiktoken:[\w.-]+|whitespace)$"
    )

    reranker_provider: RerankerProviderName = RerankerProviderName.FAKE
    # ADR-0012: chosen on the qa_v1 matrix; loads with native transformers code (no remote code).
    reranker_model: str = "Alibaba-NLP/gte-multilingual-reranker-base"
    reranker_revision: str | None = "9ba3cad4568fc0c9299265c963d1eb11df23840d"
    # Remote model code runs arbitrary Python on load; off unless a reviewed revision is pinned.
    reranker_trust_remote_code: bool = False
    reranker_max_length: int = Field(default=512, ge=32)  # query + passage tokens
    reranker_batch_size: int = Field(default=16, ge=1)
    reranker_device: str = "cpu"

    storage_backend: StorageBackend = StorageBackend.LOCAL
    storage_root: Path = Path("data/storage")
    # Second line of defence; the reverse proxy limit is the first (ADR-0010).
    max_upload_mb: int = Field(default=50, ge=1, le=1024)

    # --- Retrieval (ADR-0004) ----------------------------------------------
    vector_top_k: int = Field(default=50, ge=1)
    lexical_top_k: int = Field(default=50, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    fusion_top_k: int = Field(default=20, ge=1)  # reranker candidates (ADR-0012)
    rerank_top_k: int = Field(default=5, ge=1)
    rerank_concurrency: int = Field(default=2, ge=1)
    # HNSW candidate list size for filtered vector search; must be >= vector_top_k.
    hnsw_ef_search: int = Field(default=100, ge=1, le=1000)
    # "any": OR the query terms (recall stage for RRF); "all": websearch_to_tsquery's AND.
    lexical_match: Literal["any", "all"] = "any"

    # --- Guardrails (ADR-0005) ---------------------------------------------
    # Compared against sigmoid(rerank logit), i.e. a value in [0, 1].
    evidence_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    citation_min_ratio: int = Field(default=90, ge=0, le=100)
    max_query_chars: int = Field(default=2000, ge=1)

    # --- Cache (ADR-0006) --------------------------------------------------
    semantic_cache_min_similarity: float = Field(default=0.95, gt=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=86_400, ge=1)
    prompt_version: str = Field(default="v1", min_length=1)

    # --- Chunking (ADR-0003) -----------------------------------------------
    chunk_target_tokens: int = Field(default=450, ge=16)
    chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, lt=0.5)

    # --- Worker (ADR-0001) -------------------------------------------------
    job_lease_seconds: int = Field(default=300, ge=1)
    job_max_attempts: int = Field(default=5, ge=1)
    job_backoff_base_seconds: float = Field(default=5.0, gt=0)
    job_backoff_max_seconds: float = Field(default=600.0, gt=0)
    worker_poll_interval_seconds: float = Field(default=2.0, gt=0)

    # --- Eval gate (ADR-0008) ----------------------------------------------
    eval_gate_hit5_fail_drop: float = Field(default=0.04, ge=0.0)
    eval_gate_mrr_max_drop: float = Field(default=0.02, ge=0.0)

    @field_validator("embedding_dim")
    @classmethod
    def _embedding_dim_fits_hnsw(cls, value: int) -> int:
        if value > HNSW_MAX_DIM:
            msg = (
                f"embedding_dim={value} exceeds {HNSW_MAX_DIM}, the maximum dimension an "
                "HNSW index supports for the pgvector `vector` type"
            )
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.hnsw_ef_search < self.vector_top_k:
            msg = (
                f"hnsw_ef_search ({self.hnsw_ef_search}) must be >= vector_top_k "
                f"({self.vector_top_k}): HNSW returns at most ef_search rows per scan"
            )
            raise ValueError(msg)
        if self.rerank_top_k > self.fusion_top_k:
            msg = (
                f"rerank_top_k ({self.rerank_top_k}) must be <= fusion_top_k "
                f"({self.fusion_top_k}): the reranker can only select from fused candidates"
            )
            raise ValueError(msg)
        if self.job_backoff_base_seconds > self.job_backoff_max_seconds:
            msg = "job_backoff_base_seconds must be <= job_backoff_max_seconds"
            raise ValueError(msg)
        if self.llm_provider in PAID_LLM_PROVIDERS and not _has_secret(
            self.api_key_for(self.llm_provider)
        ):
            env_name = f"{self.llm_provider.value.upper()}_API_KEY"
            msg = f"llm_provider={self.llm_provider.value!r} requires {env_name} to be set"
            raise ValueError(msg)
        if self.embedding_provider is EmbeddingProviderName.OPENAI and not _has_secret(
            self.openai_api_key
        ):
            msg = "embedding_provider='openai' requires OPENAI_API_KEY to be set"
            raise ValueError(msg)
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def api_key_for(self, provider: LLMProviderName) -> SecretStr | None:
        """Return the API key configured for a provider, if any."""
        return {
            LLMProviderName.OPENAI: self.openai_api_key,
            LLMProviderName.ANTHROPIC: self.anthropic_api_key,
            LLMProviderName.GEMINI: self.gemini_api_key,
        }.get(provider)


def _has_secret(secret: SecretStr | None) -> bool:
    return secret is not None and bool(secret.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once from the environment and `.env`."""
    return Settings()
