"""Append-only, resumable store of judge verdicts (ADR-0016).

One JSON line per finished judgment, flushed and fsync'ed before the next call starts. A run
that crashes or is interrupted loses at most the call in flight; the next run loads the file
and only judges what is missing. A torn last line (power loss mid-write) is skipped.

The key is ``sha256(task, prompt version, prompt sha, schema sha, judge model, model digest,
num_ctx, seed, input sha)``. Any change to what the judge sees, how it is asked, or which
weights answer, gives a new key: a stale verdict is never reused. Nothing is ever deleted.

``judge_error`` records (no schema-valid output after the one repair turn) are stored too, so a
rerun does not silently retry them; ``retry_errors=True`` does that on purpose.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Status = Literal["ok", "judge_error"]


@dataclass(frozen=True, slots=True)
class JudgeIdentity:
    """Which weights grade, with which decoding settings."""

    model: str
    digest: str  # Ollama's model digest; "fake" for the fake judge
    num_ctx: int
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "digest": self.digest,
            "num_ctx": self.num_ctx,
            "seed": self.seed,
        }


def judgment_key(
    *,
    task: str,
    prompt_version: str,
    prompt_sha256: str,
    schema_sha256: str,
    identity: JudgeIdentity,
    input_sha256: str,
) -> str:
    raw = json.dumps(
        {
            "task": task,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "schema_sha256": schema_sha256,
            **identity.as_dict(),
            "input_sha256": input_sha256,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class JudgmentStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._records: dict[str, dict[str, Any]] = {}
        self.torn_lines = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    self.torn_lines += 1
                    continue
                self._records[record["key"]] = record  # last write wins

    @property
    def path(self) -> Path:
        return self._path

    def __len__(self) -> int:
        return len(self._records)

    def get(self, key: str, *, retry_errors: bool = False) -> dict[str, Any] | None:
        record = self._records.get(key)
        if record is None or (retry_errors and record["status"] == "judge_error"):
            return None
        return record

    def put(self, record: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._records[record["key"]] = record
