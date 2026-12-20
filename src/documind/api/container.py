"""Process-wide resources created in the lifespan and shared by all requests."""

from __future__ import annotations

from dataclasses import dataclass

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from documind.core.config import Settings
from documind.observability.cost import CostEstimator, PriceTable
from documind.observability.log_writer import BatchWriter
from documind.providers.factory import Providers
from documind.services.cache.answer_cache import TwoLevelAnswerCache
from documind.services.cache.circuit import RedisCircuit
from documind.services.cache.exact_cache import ExactCache
from documind.services.cache.semantic_cache import SemanticCache
from documind.services.query_log import BackgroundQueryLogSink, postgres_flush
from documind.services.security.api_keys import ApiKeyVerifier
from documind.services.security.rate_limiter import RateLimiter


@dataclass(frozen=True, slots=True)
class AppContainer:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    providers: Providers
    # Alembic head of the migrations shipped with this code, read once at startup (ADR-0009).
    expected_schema_revision: str
    circuit: RedisCircuit
    semantic_cache: SemanticCache
    answer_cache: TwoLevelAnswerCache
    query_log_writer: BatchWriter
    query_log_sink: BackgroundQueryLogSink
    cost: CostEstimator
    rate_limiter: RateLimiter
    api_keys: ApiKeyVerifier
    admin_keys: ApiKeyVerifier


def build_container(
    settings: Settings,
    *,
    engine: AsyncEngine,
    session_factory: async_sessionmaker[AsyncSession],
    redis: Redis,
    providers: Providers,
    expected_schema_revision: str,
    prices: PriceTable,
) -> AppContainer:
    """Wire the cache, the query-log writer, rate limiting and the key verifiers. Opens no
    connection; the caller starts the writer."""
    circuit = RedisCircuit(settings.redis_retry_after_seconds)
    semantic = SemanticCache(
        redis,
        circuit,
        dim=settings.embedding_dim,
        ttl_seconds=settings.cache_ttl_seconds,
        threshold=settings.cache_similarity_threshold,
    )
    writer = BatchWriter(
        postgres_flush(session_factory),
        queue_size=settings.query_log_queue_size,
        batch_size=settings.query_log_batch_size,
        flush_seconds=settings.query_log_flush_seconds,
    )
    hash_key = settings.query_log_hash_key
    return AppContainer(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        redis=redis,
        providers=providers,
        expected_schema_revision=expected_schema_revision,
        circuit=circuit,
        semantic_cache=semantic,
        answer_cache=TwoLevelAnswerCache(
            ExactCache(redis, circuit, ttl_seconds=settings.cache_ttl_seconds),
            semantic,
            negation_signature=settings.cache_negation_signature,
            direction_signature=settings.cache_direction_signature,
        ),
        query_log_writer=writer,
        query_log_sink=BackgroundQueryLogSink(
            writer,
            mode=settings.query_log_mode,
            hash_key=hash_key.get_secret_value().encode("utf-8") if hash_key else None,
        ),
        cost=CostEstimator(prices, settings.llm_provider.value),
        rate_limiter=RateLimiter(
            redis,
            circuit,
            limit=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        ),
        api_keys=ApiKeyVerifier(settings.api_key_set),
        admin_keys=ApiKeyVerifier(settings.admin_api_key_set),
    )
