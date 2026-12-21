"""Run one judge task on one item, through the resumable store (ADR-0016).

* Temperature 0 and a fixed seed come from the provider (``build_judge_provider``); the output
  schema is enforced by the vendor (Ollama: ``format`` = JSON schema).
* A schema-invalid output gets one repair turn inside the adapter; if that fails too, the
  result is a ``judge_error``. It is recorded and counted, never scored as 0.
* A provider failure (Ollama down, timeout after retries) is *not* recorded: it raises, and the
  next run judges that item again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from documind.core.errors import LLMSchemaError
from documind.domain.entities import ChatMessage
from documind.domain.ports import LLMProvider
from evals.judges.store import JudgeIdentity, JudgmentStore, Status, judgment_key
from evals.judges.tasks import JudgeInputs, Task, schema_sha256


@dataclass(frozen=True, slots=True)
class Judgment:
    task: str
    item: str
    status: Status
    value: dict[str, Any] | None  # the validated output, as JSON
    error: str | None
    cached: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class Judge:
    def __init__(
        self,
        llm: LLMProvider,
        identity: JudgeIdentity,
        store: JudgmentStore,
        *,
        retry_errors: bool = False,
    ) -> None:
        self._llm = llm
        self._identity = identity
        self._store = store
        self._retry_errors = retry_errors
        self.calls = 0  # judge calls actually made (not served from the store)

    @property
    def llm(self) -> LLMProvider:
        return self._llm

    @property
    def identity(self) -> JudgeIdentity:
        return self._identity

    def messages(self, task: Task, inputs: JudgeInputs) -> list[ChatMessage]:
        return [
            ChatMessage(role="system", content=task.prompt),
            ChatMessage(role="user", content=task.render(inputs)),
        ]

    def key(self, task: Task, inputs: JudgeInputs) -> str:
        return judgment_key(
            task=task.name,
            prompt_version=task.version,
            prompt_sha256=task.prompt_sha256,
            schema_sha256=schema_sha256(task),
            identity=self._identity,
            input_sha256=task.input_sha256(inputs),
        )

    async def run(self, task: Task, inputs: JudgeInputs, *, item: str) -> Judgment:
        key = self.key(task, inputs)
        stored = self._store.get(key, retry_errors=self._retry_errors)
        if stored is not None:
            return _judgment(stored, cached=True)

        started = time.perf_counter()
        status: Status = "ok"
        value: dict[str, Any] | None = None
        error: str | None = None
        prompt_tokens = completion_tokens = 0
        self.calls += 1
        try:
            result = await self._llm.generate_structured(self.messages(task, inputs), task.schema)
        except LLMSchemaError as exc:
            status, error = "judge_error", str(exc)[:300]
        else:
            value = result.value.model_dump(mode="json")
            prompt_tokens = result.usage.prompt_tokens
            completion_tokens = result.usage.completion_tokens
        record: dict[str, Any] = {
            "key": key,
            "task": task.name,
            "prompt_version": task.version,
            "item": item,
            "judge": self._identity.as_dict(),
            "input_sha256": task.input_sha256(inputs),
            "status": status,
            "value": value,
            "error": error,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "created_at": datetime.now(UTC).isoformat(),
        }
        self._store.put(record)
        return _judgment(record, cached=False)


def _judgment(record: dict[str, Any], *, cached: bool) -> Judgment:
    return Judgment(
        task=record["task"],
        item=record["item"],
        status=record["status"],
        value=record["value"],
        error=record["error"],
        cached=cached,
        latency_ms=float(record["latency_ms"]),
        prompt_tokens=int(record["prompt_tokens"]),
        completion_tokens=int(record["completion_tokens"]),
    )
