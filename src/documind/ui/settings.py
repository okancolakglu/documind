"""UI settings, from the environment only (``UI_*``).

The UI is a separate process that talks to the API over HTTP. It does not import the API's
settings: it needs four values, and keeping it independent keeps the UI image small (no
database, model or provider code).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class UISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UI_", extra="ignore")

    api_url: str = "http://localhost:8000"
    # X-API-Key for the client endpoints and the admin key for GET /v1/metrics. Only from the
    # environment: never typed into the UI, shown, logged or put into session state. An empty
    # admin key disables the metrics panel.
    api_key: SecretStr = SecretStr("")
    admin_api_key: SecretStr = SecretStr("")
    # Seconds to connect / to wait for a response. A local LLM answer can take ~10 s; the
    # first request after a model load longer.
    connect_timeout_seconds: float = Field(default=3.0, gt=0)
    timeout_seconds: float = Field(default=120.0, gt=0)
    # Frozen evaluation results shown on the metrics page (docs/results/phase6/full).
    results_dir: Path = Path("docs/results/phase6/full")
    # Seconds between automatic refreshes while a document is still being ingested.
    poll_seconds: float = Field(default=3.0, gt=0)

    @property
    def has_admin_key(self) -> bool:
        return bool(self.admin_api_key.get_secret_value().strip())


@lru_cache
def get_ui_settings() -> UISettings:
    return UISettings()
