"""Shared test configuration."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from documind.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolated_settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep the developer's shell environment out of the tests."""
    field_names = {name.upper() for name in Settings.model_fields}
    for key in list(os.environ):
        if key.upper() in field_names:
            monkeypatch.delenv(key, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_settings(**overrides: object) -> Settings:
    """Settings without reading any .env file."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]
