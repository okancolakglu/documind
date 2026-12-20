"""Anthropic Messages API with native structured outputs (raw HTTP, ADR-0007).

Verified against the current API documentation (2026-12):

* ``POST /v1/messages`` with ``anthropic-version: 2026-10-21``.
* JSON outputs: ``output_config.format = {"type": "json_schema", "schema": ...}``. The older
  top-level ``output_format`` parameter is deprecated. Forced tool use (``tool_choice`` any or
  tool) is rejected by the current models, so tool use is not the mechanism here.
* The schema subset excludes string/number bounds; every object needs
  ``additionalProperties: false`` (``anthropic_schema``).
* API version 2026-10-21 rejects ``temperature``/``top_p``/``top_k`` on every model, so no
  sampling parameter is sent. Depth is controlled with ``output_config.effort``.
* A safety decline is HTTP 200 with ``stop_reason: "refusal"``. For the models that support it,
  the server-side fallback (``fallbacks: "default"``, beta ``server-side-fallback-2026-07-01``)
  re-runs a declined request on a fallback model inside the same call.
* Thinking blocks (empty by default) may precede the text; only ``text`` blocks are read.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from documind.core.errors import ProviderError
from documind.domain.entities import ChatMessage, TokenUsage
from documind.providers.llm._base import Completion, HTTPLLMAdapter, as_int, check_response
from documind.providers.llm._schema import anthropic_schema

API_VERSION = "2026-10-21"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models documented to accept the server-side refusal fallback.
FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
    }
)


class AnthropicLLMProvider(HTTPLLMAdapter):
    vendor = "anthropic"

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
        effort: str | None,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_initial_seconds: float = 1.0,
    ) -> None:
        headers = {"x-api-key": api_key, "anthropic-version": API_VERSION}
        self._fallback = model_name in FALLBACK_MODELS
        if self._fallback:
            headers["anthropic-beta"] = FALLBACK_BETA
        client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )
        super().__init__(
            model_name,
            client=client,
            max_retries=max_retries,
            backoff_initial_seconds=backoff_initial_seconds,
        )
        self._max_output_tokens = max_output_tokens
        self._effort = effort

    def request_body(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        output_config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": anthropic_schema(json_schema)}
        }
        if self._effort:
            output_config["effort"] = self._effort
        body: dict[str, Any] = {
            "model": self._model_name,
            "max_tokens": self._max_output_tokens,
            "messages": [
                {"role": m.role, "content": m.content} for m in messages if m.role != "system"
            ],
            "output_config": output_config,
        }
        if system:
            body["system"] = system
        if self._fallback:
            body["fallbacks"] = "default"
        return body

    async def _complete(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> Completion:
        response = await self._client.post(
            "/v1/messages", json=self.request_body(messages, schema_name, json_schema)
        )
        body = check_response(response, self.vendor)
        if body.get("stop_reason") == "refusal":
            details = body.get("stop_details") or {}
            msg = f"anthropic declined the request (category={details.get('category')})"
            raise ProviderError(msg)
        text = "".join(
            str(block.get("text", ""))
            for block in body.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text"
        )
        usage = body.get("usage") or {}
        prompt_tokens = (
            as_int(usage.get("input_tokens"))
            + as_int(usage.get("cache_creation_input_tokens"))
            + as_int(usage.get("cache_read_input_tokens"))
        )
        return Completion(
            text=text,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=as_int(usage.get("output_tokens")),
            ),
            model=str(body.get("model") or self._model_name),
        )
