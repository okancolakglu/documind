"""Ollama ``/api/chat`` with ``format`` set to the JSON schema (structured outputs).

Ollama turns the schema into a decoding grammar, so even a small local model returns parseable
JSON. ``num_ctx`` is raised explicitly: Ollama's default context silently truncates the prompt
from the front, which would cut the system prompt and the first sources.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from documind.domain.entities import ChatMessage, TokenUsage
from documind.providers.llm._base import Completion, HTTPLLMAdapter, as_int, check_response
from documind.providers.llm._schema import ollama_schema


class OllamaLLMProvider(HTTPLLMAdapter):
    vendor = "ollama"

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
        temperature: float,
        num_ctx: int,
        think: bool | None = None,
        seed: int | None = None,
        keep_alive: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_initial_seconds: float = 1.0,
    ) -> None:
        client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds, transport=transport
        )
        super().__init__(
            model_name,
            client=client,
            max_retries=max_retries,
            backoff_initial_seconds=backoff_initial_seconds,
        )
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._num_ctx = num_ctx
        self._think = think
        self._seed = seed
        self._keep_alive = keep_alive
        # Decode speed of the last call, for measurements (tokens per second of generation).
        self.last_tokens_per_second: float | None = None

    def request_body(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "format": ollama_schema(json_schema),
            "options": {
                "temperature": self._temperature,
                "num_ctx": self._num_ctx,
                "num_predict": self._max_output_tokens,
            },
        }
        if self._seed is not None:
            body["options"]["seed"] = self._seed
        if self._think is not None:
            body["think"] = self._think
        if self._keep_alive is not None:
            body["keep_alive"] = self._keep_alive  # seconds; 0 = unload after this call
        return body

    async def _complete(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> Completion:
        response = await self._client.post(
            "/api/chat", json=self.request_body(messages, schema_name, json_schema)
        )
        body = check_response(response, self.vendor)
        eval_count = as_int(body.get("eval_count"))
        duration_ns = as_int(body.get("eval_duration"))
        self.last_tokens_per_second = eval_count / (duration_ns / 1e9) if duration_ns else None
        message = body.get("message") or {}
        return Completion(
            text=str(message.get("content") or ""),
            usage=TokenUsage(
                prompt_tokens=as_int(body.get("prompt_eval_count")), completion_tokens=eval_count
            ),
            model=str(body.get("model") or self._model_name),
        )
