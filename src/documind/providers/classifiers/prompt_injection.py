"""Transformer prompt-injection classifier (default: protectai/deberta-v3-base-prompt-injection-v2).

Optional and off by default (``INJECTION_CLASSIFIER_ENABLED``): it needs the ``ml`` extra, adds
about 0.7 GB of weights to the API process and tens of milliseconds per query on CPU. The
rule-based guard is always on; this model is a second opinion for paraphrased attacks the
regexes miss. Pin ``INJECTION_CLASSIFIER_REVISION`` before enabling it in production.

The model is English-trained. Turkish attacks are covered by the rule patterns; measure the
classifier on ``evals/datasets/injection_v1.jsonl`` before relying on it for Turkish.
"""

from __future__ import annotations

from typing import Any

import anyio
import anyio.to_thread

from documind.core.errors import ProviderError

INJECTION_LABEL = "INJECTION"


class TransformersInjectionClassifier:
    def __init__(self, model_name: str, *, revision: str | None, device: str) -> None:
        try:
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            msg = "transformers is not installed; install the 'ml' extra"
            raise ProviderError(msg) from exc
        self._model_name = model_name
        self._pipeline: Any = pipeline(
            "text-classification",
            model=model_name,
            revision=revision,
            device=device,
            truncation=True,
            max_length=512,
        )
        self._limiter = anyio.CapacityLimiter(1)

    @property
    def model_name(self) -> str:
        return self._model_name

    async def injection_probability(self, text: str) -> float:
        result = await anyio.to_thread.run_sync(self._classify, text, limiter=self._limiter)
        return result

    def _classify(self, text: str) -> float:
        output: Any = self._pipeline(text, top_k=None)
        scores = output[0] if output and isinstance(output[0], list) else output
        for item in scores:
            if str(item.get("label", "")).upper() == INJECTION_LABEL:
                return float(item["score"])
        return 0.0
