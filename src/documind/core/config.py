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
    """``ENVIRONMENT``. The canonical names are these short ones (``prod``, not ``production``)."""

    DEV = "dev"
    TEST = "test"
    STAGING = "staging"
    PROD = "prod"

    @property
    def production_like(self) -> bool:
        """Staging behaves like production: API keys are required, debug routes are off."""
        return self in (Environment.STAGING, Environment.PROD)


type Device = Literal["auto", "cpu", "cuda"]
type QueryLogMode = Literal["full", "hash", "off"]
type SemanticCacheMode = Literal["off", "shadow", "on"]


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
    # Empty = the provider's default model below (``resolved_llm_model``).
    llm_model: str = ""
    openai_llm_model: str = "gpt-5-mini"
    anthropic_llm_model: str = "claude-opus-5-5"
    gemini_llm_model: str = "gemini-2.5-flash"
    # Chosen with scripts/ollama_bench.py (Phase 4): see ADR-0007 "Local model choice".
    ollama_llm_model: str = "qwen3.5:4b"
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    # Retries of transient failures (408/409/429/5xx, network errors), with exponential backoff.
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_max_output_tokens: int = Field(default=4096, ge=64)
    # Sent only to providers that accept it (Ollama, Gemini). OpenAI's reasoning models and the
    # Anthropic API version 2026-10-21 reject sampling parameters.
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # --- Evaluation judge (ADR-0016) -----------------------------------------
    # Offline LLM-judge metrics only; never on the request path. Tests and CI use the fake judge.
    judge_provider: LLMProviderName = LLMProviderName.FAKE
    # Empty = the provider default (Ollama: gemma3:12b, a different family from the generator).
    judge_model: str = ""
    judge_max_output_tokens: int = Field(default=1024, ge=64)
    judge_timeout_seconds: float = Field(default=600.0, gt=0)
    # Sized from the longest judge prompt (five sources + answer + instructions) plus the output
    # budget and a 20% margin; a smaller context keeps the 12B judge on the GPU (ADR-0016).
    judge_num_ctx: int = Field(default=4608, ge=1024)
    # Fixed sampling seed with temperature 0. Not enough for repeatability on its own: see
    # judge_keep_alive and ADR-0016 "Determinism".
    judge_seed: int = 20261220
    # Seconds Ollama keeps the judge loaded after a call; 0 unloads it after every call.
    # Why: llama-server, Ollama's runner, keeps a host-RAM prompt cache (default limit 8 GiB,
    # ~0.5-1.1 GB per judge prompt) that Ollama 0.40.25 does not let us configure; the
    # LLAMA_ARG_CACHE_RAM variable did not reach the runner. A slot is saved into that cache
    # only when the next task starts, so a model unloaded after every call never writes a
    # cache entry: host RAM stays flat and no verdict depends on what ran before. Costs one
    # model load (~13 s) per call. Judge only; the generator keeps Ollama's default.
    judge_keep_alive: int = Field(default=0, ge=0)
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    # Ollama's default context (2048-4096 tokens) would silently cut five ~450-token sources.
    ollama_num_ctx: int = Field(default=8192, ge=1024)
    # False: thinking is not needed for grounded answers over five short sources and is slow
    # (gemma4:e4b's default thinking used ~4.5x the tokens for the same answers). Models
    # without a thinking mode accept false too (measured). None (code only) sends nothing.
    ollama_think: bool | None = False
    # Sampling seed sent as options.seed; None sends nothing (the generator's default).
    ollama_seed: int | None = None
    # Ollama keep_alive in seconds; None = Ollama's default (5 min). Set only for the judge.
    ollama_keep_alive: int | None = None
    ollama_base_url: str = "http://localhost:11434"
    anthropic_base_url: str = "https://api.anthropic.com"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    embedding_provider: EmbeddingProviderName = EmbeddingProviderName.FAKE
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = Field(default=1024, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)
    # None = DEVICE. "auto" uses CUDA when torch sees a GPU (ADR-0012, GPU measurement).
    embedding_device: Device | None = None
    # Full commit SHA of the model repo (ADR-0012, model source pinning): the safetensors
    # conversion commit of bge-m3, identical to 5617a9f plus model.safetensors. None = latest.
    embedding_revision: str | None = "9a0624b896d81da7492a910ffa53731274b6cf3d"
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
    reranker_device: Device | None = None
    # Default device of the local models. CPU by default for reproducible scores and timings.
    device: Device = "cpu"
    # On CUDA, load bge-m3 and the reranker in float16 (CPU always uses float32). Checked on
    # the retrieval eval: ADR-0012, GPU measurement.
    cuda_fp16: bool = True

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
    # Compared against sigmoid(rerank logit), i.e. a value in [0, 1]. Calibrated on qa_v1 for
    # the reranker named in evidence_threshold_calibrated_for (ADR-0005, Calibration result).
    evidence_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    # "<model>@<revision>" of the reranker the threshold was calibrated for. Startup warns when
    # the configured cross-encoder differs: its score scale is model-specific (ADR-0012).
    evidence_threshold_calibrated_for: str = (
        "Alibaba-NLP/gte-multilingual-reranker-base@9ba3cad4568fc0c9299265c963d1eb11df23840d"
    )
    citation_min_ratio: int = Field(default=90, ge=0, le=100)
    # A shorter quote ("8", "hafta") fuzzy-matches almost any chunk and proves nothing.
    citation_min_quote_chars: int = Field(default=12, ge=1)
    max_query_chars: int = Field(default=2000, ge=1)
    # Sum of the weights of the matched injection patterns at which a query is blocked.
    injection_threshold: float = Field(default=0.8, gt=0.0)
    injection_classifier_enabled: bool = False
    injection_classifier_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    # Pinned to the model's main commit of 2026-07-09 (ADR-0012, model source pinning).
    injection_classifier_revision: str | None = "90c9989b1a342275dd0d1a95aad283c04e075671"
    injection_classifier_threshold: float = Field(default=0.9, gt=0.0, le=1.0)
    not_found_message: str = "Bu bilgi yüklenen belgelerde bulunmuyor."
    blocked_message: str = "Bu istek güvenlik kuralları nedeniyle işlenemedi."
    # NUMERIC_MISMATCH: a number in the answer is not in the cited sources, even after the
    # one repair turn (ADR-0005). The information may exist, so this is not the not-found text.
    numeric_mismatch_message: str = (
        "Yanıttaki sayılar kaynaklarla doğrulanamadı; bu soru güvenilir biçimde yanıtlanamıyor."
    )
    # Experiment (ADR-0005, Phase 6): the numeric repair turn also says that sources may spell a
    # number as one joined word ("ikiyüzyetmiş" = 270). Off until measured on held-out questions.
    numeric_repair_number_words_hint: bool = False

    # --- Cache (ADR-0006) --------------------------------------------------
    # L2 semantic cache: off = no lookup, no write; shadow = look up and log the would-be hit
    # in query_logs, but never serve it; on = serve hits. L1 (exact) is always on.
    cache_semantic_mode: SemanticCacheMode = "shadow"
    # Cosine similarity (bge-m3) for an L2 hit. On cache_pairs_v1 no threshold <= 0.99 is free
    # of false hits under the number + language rules (ADR-0006, Calibration): L2 ships in shadow.
    cache_similarity_threshold: float = Field(default=0.95, gt=0.0, le=1.0)
    # Optional L2 signatures (domain/cache_keys.py); off until measured on the holdout set.
    cache_negation_signature: bool = False
    cache_direction_signature: bool = False
    cache_ttl_seconds: int = Field(default=86_400, ge=1)
    prompt_version: str = Field(default="v1", min_length=1)
    # Every Redis call is bounded: a slow Redis must not slow the query path.
    redis_socket_timeout_seconds: float = Field(default=0.5, gt=0)
    # After a Redis error, skip Redis for this long (cache MISS, in-process rate limiting).
    redis_retry_after_seconds: float = Field(default=5.0, ge=0)

    # --- API security (ADR-0015) --------------------------------------------
    # Comma-separated. Empty in dev/test = authentication off (warned at startup); staging and
    # prod refuse to start without keys.
    api_keys: SecretStr = SecretStr("")
    admin_api_keys: SecretStr = SecretStr("")  # GET /v1/metrics
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # --- Observability (ADR-0008) -------------------------------------------
    # query_logs.query_text: full text, HMAC-SHA256 with QUERY_LOG_HASH_KEY, or nothing.
    query_log_mode: QueryLogMode = "full"
    query_log_hash_key: SecretStr | None = None
    query_log_queue_size: int = Field(default=1000, ge=1)
    query_log_batch_size: int = Field(default=50, ge=1)
    query_log_flush_seconds: float = Field(default=1.0, gt=0)
    # USD per 1M tokens per provider/model (observability/cost.py).
    llm_prices_path: Path = Path("config/llm_prices.yaml")

    # --- Chunking (ADR-0003) -----------------------------------------------
    chunk_target_tokens: int = Field(default=450, ge=16)
    chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, lt=0.5)

    # --- Worker (ADR-0001) -------------------------------------------------
    job_lease_seconds: int = Field(default=300, ge=1)
    job_max_attempts: int = Field(default=5, ge=1)
    job_backoff_base_seconds: float = Field(default=5.0, gt=0)
    job_backoff_max_seconds: float = Field(default=600.0, gt=0)
    worker_poll_interval_seconds: float = Field(default=2.0, gt=0)
    # Batch mode: exit once the queue has nothing claimable (compose worker-ml, scaled to zero).
    worker_exit_when_idle: bool = False

    # --- Eval gate (ADR-0008) ----------------------------------------------
    eval_gate_hit5_fail_drop: float = Field(default=0.04, ge=0.0)
    # 0.025 = one 1 -> 2 rank slip over 20 answerable questions (ADR-0008, approved 2026-12-20).
    eval_gate_mrr_max_drop: float = Field(default=0.025, ge=0.0)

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
        if self.judge_provider is not LLMProviderName.FAKE and (
            self.judge_provider,
            self.resolved_judge_model,
        ) == (self.llm_provider, self.resolved_llm_model):
            # A model grading its own answers shares its own blind spots (ADR-0016).
            msg = (
                f"the judge ({self.judge_provider.value}/{self.resolved_judge_model}) must "
                "differ from the generator (LLM_PROVIDER/LLM_MODEL)"
            )
            raise ValueError(msg)
        if self.judge_provider in PAID_LLM_PROVIDERS and not _has_secret(
            self.api_key_for(self.judge_provider)
        ):
            env_name = f"{self.judge_provider.value.upper()}_API_KEY"
            msg = f"judge_provider={self.judge_provider.value!r} requires {env_name} to be set"
            raise ValueError(msg)
        return self

    @property
    def resolved_embedding_device(self) -> Device:
        return self.embedding_device or self.device

    @property
    def resolved_reranker_device(self) -> Device:
        return self.reranker_device or self.device

    @property
    def api_key_set(self) -> tuple[str, ...]:
        return _split_keys(self.api_keys)

    @property
    def admin_api_key_set(self) -> tuple[str, ...]:
        return _split_keys(self.admin_api_keys)

    def api_startup_errors(self) -> list[str]:
        """Reasons the API must not start with these settings (checked in the lifespan; the
        worker and the eval tools do not serve requests and skip it)."""
        errors: list[str] = []
        if self.environment.production_like:
            if not self.api_key_set:
                errors.append(f"API_KEYS must be set when ENVIRONMENT={self.environment.value}")
            if not self.admin_api_key_set:
                errors.append(
                    f"ADMIN_API_KEYS must be set when ENVIRONMENT={self.environment.value}"
                )
        if self.query_log_mode == "hash" and not _has_secret(self.query_log_hash_key):
            errors.append("QUERY_LOG_MODE=hash requires QUERY_LOG_HASH_KEY")
        return errors

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def resolved_llm_model(self) -> str:
        """``LLM_MODEL`` if set, else the configured provider's default model."""
        if self.llm_model.strip():
            return self.llm_model.strip()
        return {
            LLMProviderName.FAKE: "fake-llm",
            LLMProviderName.OPENAI: self.openai_llm_model,
            LLMProviderName.ANTHROPIC: self.anthropic_llm_model,
            LLMProviderName.GEMINI: self.gemini_llm_model,
            LLMProviderName.OLLAMA: self.ollama_llm_model,
        }[self.llm_provider]

    @property
    def resolved_judge_model(self) -> str:
        """``JUDGE_MODEL`` if set, else the judge provider's default model."""
        if self.judge_model.strip():
            return self.judge_model.strip()
        return {
            LLMProviderName.FAKE: "fake-judge",
            LLMProviderName.OPENAI: self.openai_llm_model,
            LLMProviderName.ANTHROPIC: self.anthropic_llm_model,
            LLMProviderName.GEMINI: self.gemini_llm_model,
            LLMProviderName.OLLAMA: "gemma3:12b",
        }[self.judge_provider]

    @property
    def reranker_identity(self) -> str:
        """``<model>@<revision>``: the key an evidence threshold is calibrated against."""
        return f"{self.reranker_model}@{self.reranker_revision or 'unpinned'}"

    def api_key_for(self, provider: LLMProviderName) -> SecretStr | None:
        """Return the API key configured for a provider, if any."""
        return {
            LLMProviderName.OPENAI: self.openai_api_key,
            LLMProviderName.ANTHROPIC: self.anthropic_api_key,
            LLMProviderName.GEMINI: self.gemini_api_key,
        }.get(provider)


def _split_keys(secret: SecretStr) -> tuple[str, ...]:
    return tuple(k.strip() for k in secret.get_secret_value().split(",") if k.strip())


def _has_secret(secret: SecretStr | None) -> bool:
    return secret is not None and bool(secret.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once from the environment and `.env`."""
    return Settings()
