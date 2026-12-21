"""Pure parts of the Redis cache: keys, tags, the KNN query, reply parsing, the fingerprint."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from documind.core.config import LLMProviderName
from documind.domain.entities import RetrievalMode
from documind.services.cache.exact_cache import exact_key
from documind.services.cache.scope import CacheScope, answer_fingerprint, fingerprint_parts
from documind.services.cache.semantic_cache import (
    _find_dim,
    all_results,
    create_index_args,
    first_result,
    knn_query,
    pick,
    signature_tag,
    to_float32_bytes,
)
from tests.conftest import make_settings

COLL = uuid.UUID("12345678-1234-5678-1234-567812345678")


def scope(**overrides: object) -> CacheScope:
    values: dict[str, object] = {
        "collection_id": COLL,
        "corpus_version": 3,
        "fingerprint": "abcdef0123456789",
        "mode": RetrievalMode.HYBRID_RERANK,
        "language": "tr",
    }
    values.update(overrides)
    return CacheScope(**values)  # type: ignore[arg-type]


def test_exact_key_format_and_normalisation() -> None:
    key = exact_key(scope(), "Doğum izni kaç hafta?")
    prefix = f"cache:exact:{COLL.hex}:3:abcdef0123456789:hybrid_rerank:tr:"
    assert key.startswith(prefix)
    assert len(key) == len(prefix) + 64
    assert exact_key(scope(), "  DOĞUM izni   kaç hafta ") == key


def test_every_scope_field_changes_the_key() -> None:
    base = exact_key(scope(), "q")
    for change in (
        {"collection_id": uuid.uuid4()},
        {"corpus_version": 4},
        {"fingerprint": "0" * 16},
        {"mode": RetrievalMode.VECTOR},
        {"language": "en"},
    ):
        assert exact_key(scope(**change), "q") != base, change


def test_knn_query_filters_on_every_scope_tag() -> None:
    query = knn_query(scope())
    assert query == (
        f"(@coll:{{{COLL.hex}}} @cv:{{3}} @fp:{{abcdef0123456789}} @mode:{{hybrid_rerank}} "
        "@lang:{tr})=>[KNN 5 @embedding $vec AS dist]"
    )
    assert signature_tag(frozenset()) == "none"
    assert signature_tag(frozenset({"n17"})) != signature_tag(frozenset({"n18"}))


def test_create_index_args() -> None:
    args = create_index_args(1024)
    assert args[:8] == [
        "FT.CREATE",
        "idx:semcache",
        "ON",
        "HASH",
        "PREFIX",
        "1",
        "cache:sem:",
        "SCHEMA",
    ]
    assert "DIM" in args
    assert args[args.index("DIM") + 1] == "1024"
    assert args[-1] == "COSINE"


def test_float32_bytes() -> None:
    assert len(to_float32_bytes([0.1, 0.2, 0.3])) == 12


def test_first_result_resp3_and_resp2() -> None:
    resp3 = {
        b"results": [
            {b"id": b"cache:sem:1", b"extra_attributes": {b"dist": b"0.01", b"payload": b"x"}}
        ],
        b"total_results": 1,
    }
    assert first_result(resp3) == {"dist": b"0.01", "payload": b"x"}
    assert first_result({b"results": [], b"total_results": 0}) is None
    assert first_result([1, b"cache:sem:1", [b"dist", b"0.01", b"payload", b"x"]]) == {
        "dist": b"0.01",
        "payload": b"x",
    }
    assert first_result([0]) is None


def row(dist: float, sig: str, query: str = "q") -> dict[str, Any]:
    return {"dist": str(dist).encode(), "sig_text": sig.encode(), "query": query.encode(),
            "payload": b"p"}  # fmt: skip


def test_pick_takes_the_nearest_entry_with_the_same_signature() -> None:
    results = [row(0.004, "n18", "Madde 18"), row(0.02, "n17", "Madde 17 ne der")]
    lookup = pick(results, frozenset({"n17"}), threshold=0.95)
    assert lookup.hit is not None
    assert lookup.hit.cached_question == "Madde 17 ne der"
    assert lookup.hit.similarity == pytest.approx(0.98)
    # The nearest one is reported although its signature blocked it.
    assert lookup.nearest_question == "Madde 18"
    assert lookup.nearest_similarity == pytest.approx(0.996)
    assert lookup.signature_match is False


def test_pick_stops_below_the_threshold() -> None:
    lookup = pick([row(0.10, "n17")], frozenset({"n17"}), threshold=0.95)
    assert lookup.hit is None
    assert lookup.nearest_similarity == pytest.approx(0.90)
    assert lookup.signature_match is True
    assert pick([], frozenset(), threshold=0.95).hit is None


def test_all_results_resp2_with_several_rows() -> None:
    reply = [2, b"k1", [b"dist", b"0.1"], b"k2", [b"dist", b"0.2"]]
    assert all_results(reply) == [{"dist": b"0.1"}, {"dist": b"0.2"}]


def test_find_dim_in_ft_info() -> None:
    info = {b"attributes": [{b"identifier": b"coll"}, {b"identifier": b"embedding", b"dim": 1024}]}
    assert _find_dim(info) == 1024
    assert _find_dim([b"attributes", [[b"identifier", b"embedding", b"dim", 8]]]) == 8
    assert _find_dim({b"attributes": []}) is None


def test_fingerprint_changes_with_any_part_of_the_answer_pipeline() -> None:
    base = answer_fingerprint(make_settings())
    assert len(base) == 16
    assert answer_fingerprint(make_settings()) == base  # deterministic
    for change in (
        {"llm_model": "other"},
        {"llm_provider": LLMProviderName.OLLAMA},
        {"reranker_revision": "abc"},
        {"reranker_model": "BAAI/bge-reranker-v2-m3"},
        {"embedding_revision": "abc"},
        {"embedding_model": "BAAI/bge-m3-other"},
        {"prompt_version": "v2"},
    ):
        assert answer_fingerprint(make_settings(**change)) != base, change
    assert set(fingerprint_parts(make_settings())) == {"llm", "reranker", "embedding", "prompt"}


def test_number_words_hint_is_part_of_the_fingerprint_only_when_on() -> None:
    off = make_settings()
    on = make_settings(numeric_repair_number_words_hint=True)
    assert "numeric_repair_hint" not in fingerprint_parts(off)  # default keeps old cache keys
    assert answer_fingerprint(on) != answer_fingerprint(off)
