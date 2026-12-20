"""Shared machinery of the HTTP LLM adapters (ADR-0007).

Every adapter implements one method, ``_complete``: send the conversation with the vendor's
native structured-output setting and return the raw text plus token usage. This base class adds
what all vendors need the same way:

* **Retries** of transient failures (network errors, timeouts, 408/409/429/5xx and Anthropic's
  529) with exponential backoff and jitter (tenacity). ``Retry-After`` is honoured, capped.
  Other 4xx errors fail at once: retrying a bad request or a bad key only burns quota.
* **Validation** of the output with the requested Pydantic schema, also when the vendor already
  enforced the schema: native structured output is a strong guarantee, not a proof.
* **One repair turn.** If the output does not validate, the model gets its own output and the
  validation error back once, with an instruction to answer with valid JSON only. A second
  failure raises ``LLMSchemaError``. More turns would multiply cost and latency for a model
  that is unlikely to recover.
* **Accounting.** Latency covers retries and the repair turn; usage is summed over both calls.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import httpx
from pydantic import ValidationError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from documind.core.errors import LLMSchemaError, ProviderError
from documind.core.logging import get_logger
from documind.domain.entities import ChatMessage, LLMResult, TokenUsage
from documind.domain.ports import SchemaModel

logger = get_logger(__name__)

TRANSIENT_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
MAX_RETRY_AFTER_SECONDS = 60.0
_ERROR_BODY_CHARS = 300

REPAIR_INSTRUCTION = (
    "Your previous reply could not be parsed against the required JSON schema.\n"
    "Validation error: {error}\n"
    "Reply again with only a single JSON object that matches the schema exactly. "
    "Do not add any text before or after the JSON."
)


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    usage: TokenUsage
    model: str


class TransientProviderError(ProviderError):
    """A failure that may succeed on retry. Raised inside adapters only; callers see
    ``ProviderError`` once the retries are used up."""

    code = "provider_unavailable"

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None  # an HTTP date: rare for these APIs; fall back to backoff
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)


def check_response(response: httpx.Response, vendor: str) -> dict[str, Any]:
    """Raise a transient or permanent ``ProviderError`` for an error status; else parse JSON."""
    if response.status_code >= 400:
        snippet = response.text[:_ERROR_BODY_CHARS]
        msg = f"{vendor} request failed with HTTP {response.status_code}: {snippet}"
        if response.status_code in TRANSIENT_STATUS:
            retry_after = parse_retry_after(response.headers.get("retry-after"))
            raise TransientProviderError(msg, retry_after=retry_after)
        raise ProviderError(msg)
    try:
        body = response.json()
    except ValueError as exc:
        msg = f"{vendor} returned a non-JSON response body"
        raise ProviderError(msg) from exc
    if not isinstance(body, dict):
        msg = f"{vendor} returned an unexpected response body"
        raise ProviderError(msg)
    return cast(dict[str, Any], body)


class HTTPLLMAdapter(ABC):
    vendor: str = "llm"

    def __init__(
        self,
        model_name: str,
        *,
        client: httpx.AsyncClient,
        max_retries: int,
        backoff_initial_seconds: float = 1.0,
        backoff_max_seconds: float = 30.0,
    ) -> None:
        self._model_name = model_name
        self._client = client
        self._max_retries = max_retries
        self._backoff = wait_exponential_jitter(
            multiplier=backoff_initial_seconds, max=backoff_max_seconds
        )
        self._backoff_initial = backoff_initial_seconds

    @property
    def model_name(self) -> str:
        return self._model_name

    async def aclose(self) -> None:
        await self._client.aclose()

    @abstractmethod
    async def _complete(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> Completion:
        """One vendor call with native structured output. Raise ``TransientProviderError`` for
        retryable failures and ``ProviderError`` for permanent ones."""

    async def generate_structured[T: SchemaModel](
        self, messages: Sequence[ChatMessage], schema: type[T]
    ) -> LLMResult[T]:
        started = time.perf_counter()
        name = getattr(schema, "__name__", "Output")
        json_schema = schema.model_json_schema()
        conversation = list(messages)

        first = await self._complete_with_retries(conversation, name, json_schema)
        try:
            value = _validate(schema, first.text)
            return _result(value, first.model, first.usage, started)
        except (ValidationError, ValueError) as exc:
            logger.warning(
                "llm_output_invalid", vendor=self.vendor, model=first.model, error=_brief(exc)
            )
            repair = [
                *conversation,
                ChatMessage(role="assistant", content=first.text),
                ChatMessage(role="user", content=REPAIR_INSTRUCTION.format(error=_brief(exc))),
            ]

        second = await self._complete_with_retries(repair, name, json_schema)
        usage = TokenUsage(
            prompt_tokens=first.usage.prompt_tokens + second.usage.prompt_tokens,
            completion_tokens=first.usage.completion_tokens + second.usage.completion_tokens,
        )
        try:
            value = _validate(schema, second.text)
        except (ValidationError, ValueError) as exc:
            msg = f"{self.vendor} output does not match schema {name} after one repair attempt"
            raise LLMSchemaError(msg) from exc
        logger.info("llm_output_repaired", vendor=self.vendor, model=second.model)
        return _result(value, second.model, usage, started)

    async def _complete_with_retries(
        self, messages: Sequence[ChatMessage], schema_name: str, json_schema: dict[str, Any]
    ) -> Completion:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=self._wait,
            retry=retry_if_exception_type(TransientProviderError),
            reraise=True,
            before_sleep=self._log_retry,
        )
        try:
            async for attempt in retrying:
                with attempt:
                    try:
                        return await self._complete(messages, schema_name, json_schema)
                    except httpx.TimeoutException as exc:
                        msg = f"{self.vendor} request timed out"
                        raise TransientProviderError(msg) from exc
                    except httpx.TransportError as exc:
                        msg = f"{self.vendor} request failed: {type(exc).__name__}"
                        raise TransientProviderError(msg) from exc
        except TransientProviderError as exc:
            msg = f"{exc.message} (gave up after {self._max_retries + 1} attempts)"
            raise ProviderError(msg) from exc
        raise AssertionError("unreachable")  # pragma: no cover

    def _wait(self, state: RetryCallState) -> float:
        if self._backoff_initial <= 0:  # tests
            return 0.0
        backoff = float(self._backoff(state))
        error = state.outcome.exception() if state.outcome is not None else None
        if isinstance(error, TransientProviderError) and error.retry_after is not None:
            return max(backoff, error.retry_after)
        return backoff

    def _log_retry(self, state: RetryCallState) -> None:
        error = state.outcome.exception() if state.outcome is not None else None
        logger.warning(
            "llm_retry",
            vendor=self.vendor,
            attempt=state.attempt_number,
            error=str(error)[:200] if error else None,
        )


def _validate[T: SchemaModel](schema: type[T], text: str) -> T:
    return schema.model_validate_json(strip_code_fence(text))


def strip_code_fence(text: str) -> str:
    """Some local models wrap JSON in a Markdown fence even in JSON mode."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.removesuffix("```").strip()
    return stripped


def _brief(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()[:5]
        )
    return str(exc)[:300]


def _result[T](value: T, model: str, usage: TokenUsage, started: float) -> LLMResult[T]:
    return LLMResult(
        value=value,
        model=model,
        usage=usage,
        latency_ms=(time.perf_counter() - started) * 1000.0,
    )


def as_int(value: Any) -> int:
    return value if isinstance(value, int) and value >= 0 else 0
