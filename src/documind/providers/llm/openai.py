"""OpenAI Chat Completions with Structured Outputs (``response_format: json_schema``, strict).

Strict mode constrains decoding to the schema. It requires ``additionalProperties: false`` and
every property in ``required`` on every object, which ``openai_schema`` guarantees. Sampling
parameters are not sent: OpenAI's reasoning models (gpt-5 family) reject a non-default
``temperature``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from documind.core.errors import ProviderError
from documind.domain.entities import ChatMessage, TokenUsage
from documind.providers.llm._base import Completion, HTTPLLMAdapter, as_int, check_response
from documind.providers.llm._schema import openai_schema


class OpenAILLMProvider(HTTPLLMAdapter):
    vendor = "openai"

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_initial_seconds: float = 1.0,
    ) -> None:
        client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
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

    def request_body(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": openai_schema(json_schema),
                    "strict": True,
                },
            },
            "max_completion_tokens": self._max_output_tokens,
        }

    async def _complete(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> Completion:
        response = await self._client.post(
            "/chat/completions", json=self.request_body(messages, schema_name, json_schema)
        )
        body = check_response(response, self.vendor)
        choices = body.get("choices") or []
        if not choices:
            msg = "openai returned no choices"
            raise ProviderError(msg)
        message = choices[0].get("message") or {}
        if message.get("refusal"):
            msg = f"openai refused the request: {str(message['refusal'])[:200]}"
            raise ProviderError(msg)
        usage = body.get("usage") or {}
        return Completion(
            text=str(message.get("content") or ""),
            usage=TokenUsage(
                prompt_tokens=as_int(usage.get("prompt_tokens")),
                completion_tokens=as_int(usage.get("completion_tokens")),
            ),
            model=str(body.get("model") or self._model_name),
        )
