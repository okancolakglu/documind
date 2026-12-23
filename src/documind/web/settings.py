"""Settings of the web frontend, from the environment only (``UI_*``, as for the Streamlit UI)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class WebSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UI_", extra="ignore")

    api_url: str = "http://localhost:8000"
    # Added to forwarded requests on the server. Never sent to the browser or logged.
    api_key: SecretStr = SecretStr("")
    admin_api_key: SecretStr = SecretStr("")
    connect_timeout_seconds: float = Field(default=3.0, gt=0)
    timeout_seconds: float = Field(default=120.0, gt=0)
    results_dir: Path = Path("docs/results/phase6/full")
    # Comma-separated Host names this process answers to (DNS rebinding protection).
    allowed_hosts: str = "localhost,127.0.0.1"
    # Must match the API's MAX_UPLOAD_MB and EVIDENCE_THRESHOLD: the API does not report them.
    max_upload_mb: int = Field(default=50, ge=1)
    evidence_threshold: float = Field(default=0.40, ge=0, le=1)
    poll_seconds: float = Field(default=5.0, ge=1)

    @property
    def host_list(self) -> list[str]:
        return [h.strip() for h in self.allowed_hosts.split(",") if h.strip()]
