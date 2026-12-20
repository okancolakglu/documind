"""L2 semantic cache on the Redis Query Engine (ADR-0006).

Entries are hashes ``cache:sem:{uuid}`` with TAG fields ``coll cv fp mode lang sig``, the
question, the encoded answer and the FLOAT32 query embedding, indexed by ``idx:semcache``
(HNSW, COSINE). A lookup is ``KNN 5`` **pre-filtered by the scope tags** (generation, pipeline,
mode, language), so neighbours are searched only among entries of the same scope. A hit is the
nearest of them that has the query's signature (numbers, dates and, behind flags, negation and
direction: domain/cache_keys.py) and cosine similarity >= the calibrated threshold.

The signature makes "Madde 17" and "Madde 18" (or "2023" and "2024") different questions
whatever their similarity. It is compared on the stored ``sig_text``, not filtered on its tag,
so a lookup also reports the nearest neighbour the signature rejected (shadow-mode data,
ADR-0006). ``sig`` stays a TAG for inspection with FT.SEARCH.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from array import array
from collections.abc import Sequence
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from documind.core.logging import get_logger
from documind.services.cache.circuit import RedisCircuit
from documind.services.cache.exact_cache import REDIS_ERRORS
from documind.services.cache.scope import CacheHit, CacheScope, SemanticLookup

logger = get_logger(__name__)

INDEX_NAME = "idx:semcache"
KEY_PREFIX = "cache:sem:"
TAG_FIELDS = ("coll", "cv", "fp", "mode", "lang", "sig")
SCOPE_TAGS = ("coll", "cv", "fp", "mode", "lang")
EMPTY_SIGNATURE = "none"
NEIGHBOURS = 5


def signature_text(signature: frozenset[str]) -> str:
    return ",".join(sorted(signature))


def signature_tag(signature: frozenset[str]) -> str:
    if not signature:
        return EMPTY_SIGNATURE
    return hashlib.sha256(signature_text(signature).encode("utf-8")).hexdigest()[:16]


def to_float32_bytes(vector: Sequence[float]) -> bytes:
    values = array("f", vector)
    if values.itemsize != 4:  # pragma: no cover - every supported platform has 4-byte floats
        msg = "array('f') is not FLOAT32 on this platform"
        raise RuntimeError(msg)
    return values.tobytes()


def create_index_args(dim: int) -> list[Any]:
    schema: list[Any] = []
    for field in TAG_FIELDS:
        schema += [field, "TAG"]
    schema += ["embedding", "VECTOR", "HNSW", "6", "TYPE", "FLOAT32", "DIM", str(dim)]
    schema += ["DISTANCE_METRIC", "COSINE"]
    return ["FT.CREATE", INDEX_NAME, "ON", "HASH", "PREFIX", "1", KEY_PREFIX, "SCHEMA", *schema]


def knn_query(scope: CacheScope, k: int = NEIGHBOURS) -> str:
    tags = scope.tags()
    filters = " ".join(f"@{name}:{{{tags[name]}}}" for name in SCOPE_TAGS)
    return f"({filters})=>[KNN {k} @embedding $vec AS dist]"


async def _command(redis: Redis, *args: Any) -> Any:
    """``execute_command`` is untyped in redis-py; the Query Engine commands go through here."""
    return await redis.execute_command(*args)  # type: ignore[no-untyped-call]


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def all_results(reply: Any) -> list[dict[str, Any]]:
    """The returned fields of every FT.SEARCH result, in order, for RESP3 (a map, redis-py's
    default since 8.x) and RESP2 (``[total, key, [field, value, ...], key, [...], ...]``)."""
    if isinstance(reply, dict):
        results = reply.get(b"results", reply.get("results")) or []
        out = []
        for item in results:
            attributes = item.get(b"extra_attributes", item.get("extra_attributes")) or {}
            out.append({_text(k): v for k, v in attributes.items()})
        return out
    if not reply or int(reply[0]) == 0:
        return []
    rows = []
    for raw in reply[2::2]:
        rows.append({_text(raw[i]): raw[i + 1] for i in range(0, len(raw) - 1, 2)})
    return rows


def first_result(reply: Any) -> dict[str, Any] | None:
    results = all_results(reply)
    return results[0] if results else None


def pick(
    results: Sequence[dict[str, Any]], signature: frozenset[str], threshold: float
) -> SemanticLookup:
    """Results come sorted by distance. The hit is the nearest one with the same signature and
    similarity >= threshold; the nearest one overall is reported either way."""
    if not results:
        return SemanticLookup(hit=None)
    wanted = signature_text(signature)
    nearest = results[0]
    hit = None
    for fields in results:
        similarity = 1.0 - float(_text(fields["dist"]))
        if similarity < threshold:
            break
        if _text(fields.get("sig_text", b"")) == wanted:
            hit = CacheHit(
                payload=_text(fields["payload"]),
                similarity=similarity,
                cached_question=_text(fields.get("query", b"")),
            )
            break
    return SemanticLookup(
        hit=hit,
        nearest_similarity=1.0 - float(_text(nearest["dist"])),
        nearest_question=_text(nearest.get("query", b"")),
        signature_match=_text(nearest.get("sig_text", b"")) == wanted,
    )


def _find_dim(info: Any) -> int | None:
    """The DIM of the ``embedding`` attribute in an FT.INFO reply (nested lists)."""
    if isinstance(info, list | tuple):
        items = list(info)
        for i, item in enumerate(items[:-1]):
            if isinstance(item, bytes | str) and _text(item).lower() == "dim":
                return int(_text(items[i + 1]))
        for item in items:
            found = _find_dim(item)
            if found is not None:
                return found
    if isinstance(info, dict):
        return _find_dim([x for kv in info.items() for x in kv])
    return None


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        circuit: RedisCircuit,
        *,
        dim: int,
        ttl_seconds: int,
        threshold: float,
    ) -> None:
        self._redis = redis
        self._circuit = circuit
        self._dim = dim
        self._ttl = ttl_seconds
        self._threshold = threshold
        self._index_ready = False
        self._disabled = False

    @property
    def threshold(self) -> float:
        return self._threshold

    async def ensure_index(self) -> bool:
        """Create ``idx:semcache`` if it does not exist (FT.INFO, then FT.CREATE). Idempotent;
        safe to call from several processes. Returns whether L2 is usable."""
        if self._index_ready or self._disabled:
            return self._index_ready
        try:
            try:
                info = await _command(self._redis, "FT.INFO", INDEX_NAME)
            except ResponseError:  # unknown index
                try:
                    await _command(self._redis, *create_index_args(self._dim))
                    logger.info("semantic_cache_index_created", index=INDEX_NAME, dim=self._dim)
                except ResponseError as exc:
                    if "already exists" not in str(exc).lower():  # a concurrent creator won
                        return self._refused(exc)
                info = await _command(self._redis, "FT.INFO", INDEX_NAME)
        except ResponseError as exc:
            return self._refused(exc)
        except REDIS_ERRORS as exc:
            self._circuit.failed("semantic_cache_index", exc)
            return False
        dim = _find_dim(info)
        if dim is not None and dim != self._dim:
            # Queries with the wrong vector size would fail on every request.
            logger.error(
                "semantic_cache_dim_mismatch",
                index=INDEX_NAME,
                index_dim=dim,
                embedding_dim=self._dim,
                fix=f"FT.DROPINDEX {INDEX_NAME} (entries expire by TTL)",
            )
            self._disabled = True
            return False
        self._index_ready = True
        return True

    def _refused(self, exc: Exception) -> bool:
        """Redis answered but refused the index: a configuration problem, not an outage. L2 is
        disabled for this process and the circuit is left alone, so L1 and the rate limiter keep
        using Redis. Measured: the Query Engine refuses FT.CREATE on any database but 0
        ("Cannot create index on db != 0"), so REDIS_URL must name database 0."""
        logger.error(
            "semantic_cache_disabled",
            index=INDEX_NAME,
            error=type(exc).__name__,
            detail=str(exc)[:300],
            fix="REDIS_URL must use database 0 (the Query Engine indexes db 0 only)",
        )
        self._disabled = True
        return False

    async def get(
        self,
        scope: CacheScope,
        embedding: Sequence[float],
        signature: frozenset[str],
    ) -> SemanticLookup | None:
        """None when L2 is unavailable (Redis down, index unusable)."""
        if not self._circuit.available or not await self.ensure_index():
            return None
        try:
            reply = await _command(
                self._redis,
                "FT.SEARCH",
                INDEX_NAME,
                knn_query(scope),
                "PARAMS", "2", "vec", to_float32_bytes(embedding),
                "SORTBY", "dist",
                "RETURN", "4", "payload", "query", "sig_text", "dist",
                "LIMIT", "0", str(NEIGHBOURS),
                "DIALECT", "2",
            )  # fmt: skip
        except REDIS_ERRORS as exc:
            self._circuit.failed("cache_semantic_get", exc)
            return None
        self._circuit.succeeded()
        return pick(all_results(reply), signature, self._threshold)

    async def put(
        self,
        scope: CacheScope,
        question: str,
        embedding: Sequence[float],
        signature: frozenset[str],
        payload: str,
    ) -> None:
        if not self._circuit.available or not await self.ensure_index():
            return
        key = f"{KEY_PREFIX}{uuid.uuid4().hex}"
        mapping: dict[str, str | bytes] = {
            **scope.tags(),
            "sig": signature_tag(signature),
            "sig_text": signature_text(signature),
            "query": question,
            "payload": payload,
            "embedding": to_float32_bytes(embedding),
            "created_at": str(int(time.time())),
        }
        try:
            # MULTI/EXEC: a hash without its TTL would never be evicted under volatile-lru.
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.hset(key, mapping=mapping)  # type: ignore[arg-type]
                pipe.expire(key, self._ttl)
                await pipe.execute()
        except REDIS_ERRORS as exc:
            self._circuit.failed("cache_semantic_put", exc)
