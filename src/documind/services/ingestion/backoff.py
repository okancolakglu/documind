"""Retry backoff for ingestion jobs (ADR-0001)."""

from __future__ import annotations

import random


def retry_delay(
    attempts: int, *, base_seconds: float, max_seconds: float, rng: random.Random
) -> float:
    """Exponential backoff with "equal jitter": half deterministic, half random.

    ``delay = min(max, base * 2**attempts)``, and the result lies in ``[delay/2, delay]``. The
    jitter keeps many jobs that failed together (for example during a provider outage) from
    retrying in lock-step.
    """
    ceiling = min(max_seconds, base_seconds * (2 ** max(attempts, 0)))
    return ceiling / 2 + rng.uniform(0, ceiling / 2)
