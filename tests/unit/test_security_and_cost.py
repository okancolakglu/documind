"""API keys, the rate limiter's in-process fallback, the Redis circuit, the price table and the
startup checks (ADR-0015, ADR-0008)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from documind.core.config import Environment
from documind.domain.entities import TokenUsage
from documind.observability.cost import CostEstimator, PriceTable
from documind.services.cache.circuit import RedisCircuit
from documind.services.security.api_keys import ApiKeyVerifier, key_id
from documind.services.security.rate_limiter import InMemoryFixedWindow, RateLimiter
from tests.conftest import make_settings

ROOT = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_api_key_verifier() -> None:
    verifier = ApiKeyVerifier(["alpha", "beta"])
    assert verifier.enabled
    assert verifier.verify("beta") == key_id("beta")
    assert verifier.verify("gamma") is None
    assert verifier.verify(None) is None
    assert verifier.verify("alph") is None
    assert len(key_id("beta")) == 12
    assert not ApiKeyVerifier([]).enabled


def test_keys_are_parsed_from_comma_separated_settings() -> None:
    settings = make_settings(api_keys=" a , b,,c ", admin_api_keys="z")
    assert settings.api_key_set == ("a", "b", "c")
    assert settings.admin_api_key_set == ("z",)


def test_in_memory_fixed_window() -> None:
    clock = Clock(120.0)
    limiter = InMemoryFixedWindow(clock=clock)
    decisions = [limiter.hit("c", limit=2, window_seconds=60) for _ in range(3)]
    assert [d.allowed for d in decisions] == [True, True, False]
    assert decisions[2].retry_after_seconds == 60
    assert all(d.degraded for d in decisions)
    assert limiter.hit("other", limit=2, window_seconds=60).allowed  # per client
    clock.now = 180.0  # the next window
    assert limiter.hit("c", limit=2, window_seconds=60).allowed


class BrokenRedis:
    def pipeline(self, transaction: bool = True) -> BrokenRedis:
        raise RedisConnectionError("down")


async def test_rate_limiter_degrades_to_the_process_when_redis_fails() -> None:
    clock = Clock()
    limiter = RateLimiter(
        BrokenRedis(),  # type: ignore[arg-type]
        RedisCircuit(5.0, clock=clock),
        limit=2,
        window_seconds=60,
        clock=clock,
    )
    decisions = [await limiter.hit("k") for _ in range(3)]
    assert [d.allowed for d in decisions] == [True, True, False]
    assert all(d.degraded for d in decisions)


def test_circuit_opens_after_a_failure_and_closes_after_the_pause() -> None:
    clock = Clock(0.0)
    circuit = RedisCircuit(5.0, clock=clock)
    assert circuit.available
    circuit.failed("op", RuntimeError("x"))
    assert not circuit.available
    clock.now = 5.0
    assert circuit.available


def test_price_table_file_is_valid() -> None:
    table = PriceTable.load(ROOT / "config" / "llm_prices.yaml")
    assert {"ollama", "fake"} <= table.local_providers
    assert table.prices["anthropic/claude-opus-5-5"].input_per_million == Decimal("4.00")


def test_cost_estimates() -> None:
    table = PriceTable.from_mapping(
        {"local_providers": ["ollama"], "models": {"anthropic/m": {"input": 4, "output": 20}}}
    )
    usage = TokenUsage(prompt_tokens=1_000, completion_tokens=500)
    assert table.estimate("anthropic", "m", usage) == Decimal("0.014000")
    assert table.estimate("ollama", "qwen3.5:4b", usage) == Decimal(0)
    assert table.estimate("anthropic", "unknown", usage) is None  # unknown, never a silent 0
    assert table.estimate("anthropic", "m", None) == Decimal(0)  # no LLM call (cache hit)
    assert CostEstimator(table, "anthropic")("m", usage) == Decimal("0.014000")


@pytest.mark.parametrize("environment", [Environment.STAGING, Environment.PROD])
def test_production_like_environments_need_keys(environment: Environment) -> None:
    assert environment.production_like
    errors = make_settings(environment=environment).api_startup_errors()
    assert any("API_KEYS" in e for e in errors)
    assert any("ADMIN_API_KEYS" in e for e in errors)
    assert not make_settings(
        environment=environment, api_keys="a", admin_api_keys="b"
    ).api_startup_errors()


def test_dev_and_test_start_without_keys() -> None:
    for environment in (Environment.DEV, Environment.TEST):
        assert not environment.production_like
        assert make_settings(environment=environment).api_startup_errors() == []


def test_environment_names_are_the_short_ones() -> None:
    assert [e.value for e in Environment] == ["dev", "test", "staging", "prod"]
    with pytest.raises(ValueError, match="environment"):
        make_settings(environment="production")


def test_hash_mode_needs_a_key() -> None:
    assert make_settings(query_log_mode="hash").api_startup_errors() == [
        "QUERY_LOG_MODE=hash requires QUERY_LOG_HASH_KEY"
    ]
    assert make_settings(query_log_mode="hash", query_log_hash_key="k").api_startup_errors() == []


def test_device_settings() -> None:
    assert make_settings().resolved_embedding_device == "cpu"
    assert make_settings(device="auto").resolved_reranker_device == "auto"
    assert make_settings(device="cuda", reranker_device="cpu").resolved_reranker_device == "cpu"
    with pytest.raises(ValueError, match="device"):
        make_settings(device="mps")
