"""API key verification (ADR-0015).

Keys come from settings (``API_KEYS``, ``ADMIN_API_KEYS``, comma-separated). The presented key
is compared against every configured key with ``hmac.compare_digest``, and the loop does not stop
at the first match, so the response time does not reveal which key, or how much of one, matched.
Only a short SHA-256 prefix of a key (``key_id``) is used for rate-limit counters and logs; the
key itself is never stored or logged.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence


def key_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class ApiKeyVerifier:
    def __init__(self, keys: Sequence[str]) -> None:
        self._keys = tuple(k.encode("utf-8") for k in keys)

    @property
    def enabled(self) -> bool:
        return bool(self._keys)

    def verify(self, presented: str | None) -> str | None:
        """The key id of a valid key, else ``None``."""
        if presented is None:
            return None
        candidate = presented.encode("utf-8")
        matched = False
        for key in self._keys:
            matched |= hmac.compare_digest(candidate, key)
        return key_id(presented) if matched else None
