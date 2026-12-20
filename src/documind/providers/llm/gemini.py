"""Gemini ``generateContent`` with ``responseSchema`` (raw HTTP, ADR-0007).

``responseMimeType: application/json`` plus ``responseSchema`` (an OpenAPI 3 subset, see
``gemini_schema``) constrains decoding. System messages go to ``systemInstruction``; the
assistant role is called ``model``. Thinking tokens of the 2.5 models are billed as output and
counted as completion tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

import httpx

from documind.core.errors import ProviderError
from documind.domain.entities import ChatMessage, TokenUsage
from documind.providers.llm._base import Completion, HTTPLLMAdapter, as_int, check_response
from documind.providers.llm._schema import gemini_schema

_BLOCKED_FINISH = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"})


class GeminiLLMProvider(HTTPLLMAdapter):
    vendor = "gemini"

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str,
        base_url: str,
        timeout_seconds: float,
        max_retries: int,
        max_output_tokens: int,
        temperature: float,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_initial_seconds: float = 1.0,
    ) -> None:
        client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"x-goog-api-key": api_key},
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
        self._temperature = temperature

    def request_body(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> dict[str, Any]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        body: dict[str, Any] = {
            "contents": [
                {
                    "role": "model" if m.role == "assistant" else "user",
                    "parts": [{"text": m.content}],
                }
                for m in messages
                if m.role != "system"
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": gemini_schema(json_schema),
                "temperature": self._temperature,
                "maxOutputTokens": self._max_output_tokens,
            },
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    async def _complete(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> Completion:
        path = f"/models/{quote(self._model_name, safe='')}:generateContent"
        response = await self._client.post(
            path, json=self.request_body(messages, schema_name, json_schema)
        )
        body = check_response(response, self.vendor)
        feedback = body.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            msg = f"gemini blocked the prompt ({feedback['blockReason']})"
            raise ProviderError(msg)
        candidates = body.get("candidates") or []
        if not candidates:
            msg = "gemini returned no candidates"
            raise ProviderError(msg)
        candidate = candidates[0]
        if candidate.get("finishReason") in _BLOCKED_FINISH:
            msg = f"gemini stopped the answer ({candidate['finishReason']})"
            raise ProviderError(msg)
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(
            str(p.get("text", "")) for p in parts if isinstance(p, dict) and not p.get("thought")
        )
        usage = body.get("usageMetadata") or {}
        return Completion(
            text=text,
            usage=TokenUsage(
                prompt_tokens=as_int(usage.get("promptTokenCount")),
                completion_tokens=as_int(usage.get("candidatesTokenCount"))
                + as_int(usage.get("thoughtsTokenCount")),
            ),
            model=str(body.get("modelVersion") or self._model_name),
        )
