"""Keyset pagination helpers. Cursors are opaque, URL-safe strings."""

from __future__ import annotations

import base64
import binascii
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from documind.core.errors import InvalidInputError


@dataclass(frozen=True, slots=True)
class Cursor:
    key: tuple[datetime, uuid.UUID]

    def encode(self) -> str:
        raw = f"{self.key[0].isoformat()}|{self.key[1]}".encode()
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @classmethod
    def decode(cls, value: str) -> Cursor:
        try:
            padded = value + "=" * (-len(value) % 4)
            created, ident = base64.urlsafe_b64decode(padded).decode().split("|", 1)
            return cls((datetime.fromisoformat(created), uuid.UUID(ident)))
        except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
            msg = "invalid pagination cursor"
            raise InvalidInputError(msg) from exc


@dataclass(frozen=True, slots=True)
class Page[T]:
    items: list[T]
    next_cursor: str | None

    @classmethod
    def from_items(
        cls,
        items: Sequence[T],
        limit: int,
        *,
        key: Callable[[T], tuple[datetime, uuid.UUID]],
    ) -> Page[T]:
        """``items`` were fetched with ``limit + 1``; the extra row tells whether more exist."""
        page = list(items[:limit])
        has_more = len(items) > limit
        return cls(page, Cursor(key(page[-1])).encode() if has_more and page else None)
