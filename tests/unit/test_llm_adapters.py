"""LLM adapters against mocked HTTP (respx). No network, no paid API (CLAUDE.md rule 3)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import respx

from documind.core.errors import LLMSchemaError, ProviderError
from documind.domain.entities import ChatMessage
from documind.providers.llm._base import HTTPLLMAdapter, strip_code_fence
from documind.providers.llm.anthropic import API_VERSION, FALLBACK_BETA, AnthropicLLMProvider
from documind.providers.llm.gemini import GeminiLLMProvider
from documind.providers.llm.ollama import OllamaLLMProvider
from documind.providers.llm.openai import OpenAILLMProvider
from documind.schemas.query import LLMAnswer

MESSAGES = (
    ChatMessage(role="system", content="SYSTEM RULES"),
    ChatMessage(role="user", content="Soru: izin kaç gün?"),
)
VALID = {
    "answerable": True,
    "answer": "On dört gün.",
    "citations": [{"source_id": "S1", "quote": "yıllık ücretli izin süresi"}],
}
INVALID = {"answerable": "maybe", "answer": 3}


def openai_reply(payload: object, *, prompt: int = 11, completion: int = 7) -> dict[str, Any]:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return {
        "model": "gpt-5-mini-2026",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def anthropic_reply(payload: object) -> dict[str, Any]:
    return {
        "model": "claude-opus-5-5",
        "stop_reason": "end_turn",
        "content": [
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": json.dumps(payload)},
        ],
        "usage": {
            "input_tokens": 100,
            "cache_read_input_tokens": 20,
            "cache_creation_input_tokens": 5,
            "output_tokens": 30,
        },
    }


def gemini_reply(payload: object) -> dict[str, Any]:
    return {
        "modelVersion": "gemini-2.5-flash-001",
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "thinking...", "thought": True},
                        {"text": json.dumps(payload)},
                    ]
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 40,
            "candidatesTokenCount": 12,
            "thoughtsTokenCount": 8,
        },
    }


def ollama_reply(payload: object) -> dict[str, Any]:
    return {
        "model": "qwen2.5:7b-instruct",
        "message": {"role": "assistant", "content": json.dumps(payload)},
        "prompt_eval_count": 50,
        "eval_count": 20,
        "eval_duration": 2_000_000_000,
    }


def openai(**kwargs: Any) -> OpenAILLMProvider:
    return OpenAILLMProvider(
        "gpt-5-mini",
        api_key="sk-test",
        base_url="https://api.openai.test/v1",
        timeout_seconds=5,
        max_retries=kwargs.pop("max_retries", 2),
        max_output_tokens=512,
        backoff_initial_seconds=0,
        **kwargs,
    )


def anthropic(model: str = "claude-opus-5-5") -> AnthropicLLMProvider:
    return AnthropicLLMProvider(
        model,
        api_key="ak-test",
        base_url="https://api.anthropic.test",
        timeout_seconds=5,
        max_retries=2,
        max_output_tokens=1024,
        effort="medium",
        backoff_initial_seconds=0,
    )


def gemini() -> GeminiLLMProvider:
    return GeminiLLMProvider(
        "gemini-2.5-flash",
        api_key="gk-test",
        base_url="https://gemini.test/v1beta",
        timeout_seconds=5,
        max_retries=2,
        max_output_tokens=512,
        temperature=0.0,
        backoff_initial_seconds=0,
    )


def ollama() -> OllamaLLMProvider:
    return OllamaLLMProvider(
        "qwen2.5:7b-instruct",
        base_url="http://ollama.test:11434",
        timeout_seconds=5,
        max_retries=2,
        max_output_tokens=512,
        temperature=0.0,
        num_ctx=8192,
        think=False,
        backoff_initial_seconds=0,
    )


def sent(route: respx.Route, index: int = -1) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls[index].request.content)
    return body


# ------------------------------------------------------------------------- request shapes


@respx.mock
async def test_openai_uses_strict_json_schema_and_maps_usage() -> None:
    route = respx.post("https://api.openai.test/v1/chat/completions").respond(
        json=openai_reply(VALID)
    )
    result = await openai().generate_structured(MESSAGES, LLMAnswer)

    assert result.value == LLMAnswer.model_validate(VALID)
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (11, 7)
    assert result.model == "gpt-5-mini-2026"
    assert result.latency_ms >= 0
    request = route.calls[0].request
    assert request.headers["authorization"] == "Bearer sk-test"
    body = sent(route)
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["strict"] is True
    schema = fmt["json_schema"]["schema"]
    assert "$defs" not in json.dumps(schema)
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"answerable", "answer", "citations"}
    item = schema["properties"]["citations"]["items"]
    assert item["additionalProperties"] is False
    assert item["properties"]["source_id"]["enum"] == ["S1", "S2", "S3", "S4", "S5"]
    assert "temperature" not in body  # reasoning models reject it
    assert body["messages"][0] == {"role": "system", "content": "SYSTEM RULES"}


@respx.mock
async def test_anthropic_uses_output_config_format_and_no_sampling_params() -> None:
    route = respx.post("https://api.anthropic.test/v1/messages").respond(
        json=anthropic_reply(VALID)
    )
    result = await anthropic().generate_structured(MESSAGES, LLMAnswer)

    assert result.value.answer == "On dört gün."
    # Cache reads and writes are input tokens too.
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (125, 30)
    request = route.calls[0].request
    assert request.headers["x-api-key"] == "ak-test"
    assert request.headers["anthropic-version"] == API_VERSION
    assert request.headers["anthropic-beta"] == FALLBACK_BETA
    body = sent(route)
    assert body["system"] == "SYSTEM RULES"
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["effort"] == "medium"
    assert body["fallbacks"] == "default"
    assert not {"temperature", "top_p", "top_k", "output_format", "tools"} & set(body)
    assert body["output_config"]["format"]["schema"]["additionalProperties"] is False


@respx.mock
async def test_anthropic_older_model_gets_no_fallback_beta() -> None:
    route = respx.post("https://api.anthropic.test/v1/messages").respond(
        json=anthropic_reply(VALID)
    )
    await anthropic("claude-haiku-4-5").generate_structured(MESSAGES, LLMAnswer)
    assert "anthropic-beta" not in route.calls[0].request.headers
    assert "fallbacks" not in sent(route)


@respx.mock
async def test_anthropic_refusal_is_a_provider_error_without_retry() -> None:
    route = respx.post("https://api.anthropic.test/v1/messages").respond(
        json={
            "model": "claude-opus-5-5",
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "cyber"},
            "content": [],
            "usage": {"input_tokens": 5, "output_tokens": 0},
        }
    )
    with pytest.raises(ProviderError, match="declined"):
        await anthropic().generate_structured(MESSAGES, LLMAnswer)
    assert route.call_count == 1


@respx.mock
async def test_gemini_uses_response_schema_and_counts_thinking_tokens() -> None:
    route = respx.post(
        "https://gemini.test/v1beta/models/gemini-2.5-flash:generateContent"
    ).respond(json=gemini_reply(VALID))
    result = await gemini().generate_structured(MESSAGES, LLMAnswer)

    assert result.value.citations[0].source_id == "S1"
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (40, 20)
    assert route.calls[0].request.headers["x-goog-api-key"] == "gk-test"
    body = sent(route)
    config = body["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert "additionalProperties" not in json.dumps(config["responseSchema"])
    assert "const" not in json.dumps(config["responseSchema"])
    assert body["systemInstruction"] == {"parts": [{"text": "SYSTEM RULES"}]}
    assert [c["role"] for c in body["contents"]] == ["user"]


@respx.mock
async def test_gemini_safety_stop_is_a_provider_error() -> None:
    respx.post("https://gemini.test/v1beta/models/gemini-2.5-flash:generateContent").respond(
        json={"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}
    )
    with pytest.raises(ProviderError, match="SAFETY"):
        await gemini().generate_structured(MESSAGES, LLMAnswer)


@respx.mock
async def test_ollama_sends_schema_as_format_and_measures_speed() -> None:
    route = respx.post("http://ollama.test:11434/api/chat").respond(json=ollama_reply(VALID))
    provider = ollama()
    result = await provider.generate_structured(MESSAGES, LLMAnswer)

    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (50, 20)
    assert provider.last_tokens_per_second == pytest.approx(10.0)
    body = sent(route)
    assert body["stream"] is False
    assert body["format"]["type"] == "object"
    assert body["options"] == {"temperature": 0.0, "num_ctx": 8192, "num_predict": 512}
    assert body["think"] is False


# ------------------------------------------------------------------------ retries / errors


@respx.mock
async def test_transient_errors_are_retried_then_succeed() -> None:
    route = respx.post("https://api.openai.test/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "0"}, json={"error": "rate"}),
            httpx.Response(503, json={"error": "busy"}),
            httpx.Response(200, json=openai_reply(VALID)),
        ]
    )
    result = await openai(max_retries=3).generate_structured(MESSAGES, LLMAnswer)
    assert result.value.answerable is True
    assert route.call_count == 3


@respx.mock
async def test_network_timeout_is_retried() -> None:
    route = respx.post("https://api.openai.test/v1/chat/completions").mock(
        side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, json=openai_reply(VALID))]
    )
    await openai().generate_structured(MESSAGES, LLMAnswer)
    assert route.call_count == 2


@respx.mock
async def test_retries_are_bounded_and_end_in_provider_error() -> None:
    route = respx.post("https://api.openai.test/v1/chat/completions").respond(
        500, json={"error": "down"}
    )
    with pytest.raises(ProviderError, match="gave up after 3 attempts"):
        await openai(max_retries=2).generate_structured(MESSAGES, LLMAnswer)
    assert route.call_count == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
@respx.mock
async def test_permanent_client_errors_are_not_retried(status: int) -> None:
    route = respx.post("https://api.openai.test/v1/chat/completions").respond(
        status, json={"error": {"message": "bad"}}
    )
    with pytest.raises(ProviderError, match=f"HTTP {status}") as info:
        await openai().generate_structured(MESSAGES, LLMAnswer)
    assert not isinstance(info.value, LLMSchemaError)
    assert route.call_count == 1


# ------------------------------------------------------------------------------ repair


@respx.mock
async def test_invalid_output_gets_one_repair_turn_and_usage_is_summed() -> None:
    route = respx.post("https://api.openai.test/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=openai_reply(INVALID, prompt=10, completion=5)),
            httpx.Response(200, json=openai_reply(VALID, prompt=20, completion=6)),
        ]
    )
    result = await openai().generate_structured(MESSAGES, LLMAnswer)

    assert result.value.answer == "On dört gün."
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (30, 11)
    repair = sent(route, 1)["messages"]
    assert repair[-2] == {"role": "assistant", "content": json.dumps(INVALID)}
    assert repair[-1]["role"] == "user"
    assert "could not be parsed" in repair[-1]["content"]
    assert "answerable" in repair[-1]["content"]  # the validation error is quoted


@respx.mock
async def test_second_invalid_output_raises_schema_error() -> None:
    route = respx.post("http://ollama.test:11434/api/chat").mock(
        side_effect=[
            httpx.Response(200, json=ollama_reply(INVALID)),
            httpx.Response(200, json={"message": {"content": "not json at all"}}),
        ]
    )
    with pytest.raises(LLMSchemaError, match="after one repair attempt"):
        await ollama().generate_structured(MESSAGES, LLMAnswer)
    assert route.call_count == 2


@pytest.mark.parametrize(
    "factory",
    [openai, anthropic, gemini, ollama],
    ids=["openai", "anthropic", "gemini", "ollama"],
)
async def test_every_adapter_is_an_http_llm_adapter(
    factory: Callable[[], HTTPLLMAdapter],
) -> None:
    adapter = factory()
    assert isinstance(adapter, HTTPLLMAdapter)
    await adapter.aclose()


def test_code_fences_are_stripped() -> None:
    assert strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_code_fence('  {"a": 1} ') == '{"a": 1}'
