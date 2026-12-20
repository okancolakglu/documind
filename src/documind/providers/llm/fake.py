"""Deterministic fake LLM provider for tests and CI (paid APIs are never called there).

Responses come from a FIFO queue of scripted outputs. When the queue is empty, they come from an
optional ``responder`` callable that can compute an output from the messages. Each output is
validated against the requested schema exactly like a real adapter does. Every call is recorded
so tests can assert on the prompt.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from documind.core.errors import LLMSchemaError, ProviderError
from documind.domain.entities import ChatMessage, LLMResult, TokenUsage
from documind.domain.ports import SchemaModel

type FakeOutput = str | Mapping[str, Any]
type Responder = Callable[[Sequence[ChatMessage], type[SchemaModel]], FakeOutput]


@dataclass(frozen=True, slots=True)
class FakeLLMCall:
    messages: tuple[ChatMessage, ...]
    schema_name: str


class FakeLLMProvider:
    def __init__(
        self,
        responses: Iterable[FakeOutput] = (),
        *,
        responder: Responder | None = None,
        model_name: str = "fake-llm",
    ) -> None:
        self._queue: deque[FakeOutput] = deque(responses)
        self._responder = responder
        self._model_name = model_name
        self.calls: list[FakeLLMCall] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def enqueue(self, *outputs: FakeOutput) -> None:
        self._queue.extend(outputs)

    def set_responder(self, responder: Responder | None) -> None:
        """Answer every call without a scripted output with ``responder`` (tests)."""
        self._responder = responder

    async def generate_structured[T: SchemaModel](
        self, messages: Sequence[ChatMessage], schema: type[T]
    ) -> LLMResult[T]:
        started = time.perf_counter()
        self.calls.append(FakeLLMCall(messages=tuple(messages), schema_name=schema.__name__))
        payload = _to_json(self._next_output(messages, schema))
        try:
            value = schema.model_validate_json(payload)
        except ValidationError as exc:
            msg = f"fake LLM output does not match schema {schema.__name__}"
            raise LLMSchemaError(msg) from exc
        usage = TokenUsage(
            prompt_tokens=sum(len(m.content.split()) for m in messages),
            completion_tokens=len(payload.split()),
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return LLMResult(value=value, model=self._model_name, usage=usage, latency_ms=latency_ms)

    def _next_output(
        self, messages: Sequence[ChatMessage], schema: type[SchemaModel]
    ) -> FakeOutput:
        if self._queue:
            return self._queue.popleft()
        if self._responder is not None:
            return self._responder(messages, schema)
        msg = "FakeLLMProvider has no scripted response left and no responder"
        raise ProviderError(msg)


def _to_json(output: FakeOutput) -> str:
    return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
