"""The UI's only way to the system: the public HTTP API, through httpx.

Keys are read from the settings when a request is built and go only into its headers. They are
never returned, stored in Streamlit's session state or logged.
"""

from __future__ import annotations

from typing import Any

import httpx

from documind.ui.settings import UISettings

type Json = dict[str, Any]


class ApiUnavailableError(Exception):
    """The API could not be reached, or did not answer in time."""


class ApiError(Exception):
    """The API answered with an error envelope (or a non-JSON error)."""

    def __init__(self, status: int, code: str, message: str, request_id: str | None = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.request_id = request_id


class ApiClient:
    def __init__(self, settings: UISettings, transport: httpx.BaseTransport | None = None) -> None:
        self._settings = settings
        self._transport = transport

    @property
    def base_url(self) -> str:
        return self._settings.api_url.rstrip("/")

    def _client(self, *, admin: bool = False) -> httpx.Client:
        key = (self._settings.admin_api_key if admin else self._settings.api_key).get_secret_value()
        headers = {"X-API-Key": key} if key.strip() else {}
        timeout = httpx.Timeout(
            self._settings.timeout_seconds, connect=self._settings.connect_timeout_seconds
        )
        return httpx.Client(
            base_url=self.base_url, headers=headers, timeout=timeout, transport=self._transport
        )

    def _request(self, method: str, path: str, *, admin: bool = False, **kwargs: Any) -> Any:
        try:
            with self._client(admin=admin) as client:
                response = client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            msg = f"the API at {self.base_url} did not answer in time ({type(exc).__name__})"
            raise ApiUnavailableError(msg) from exc
        except httpx.TransportError as exc:
            msg = f"the API at {self.base_url} is not reachable ({type(exc).__name__})"
            raise ApiUnavailableError(msg) from exc
        if response.is_error:
            raise _api_error(response)
        return response.json() if response.content else None

    # ------------------------------------------------------------------ endpoints

    def health(self) -> Json:
        result: Json = self._request("GET", "/health")
        return result

    def list_collections(self) -> list[Json]:
        page: Json = self._request("GET", "/v1/collections", params={"limit": 200})
        items: list[Json] = page["items"]
        return items

    def create_collection(self, name: str, ts_config: str) -> Json:
        result: Json = self._request(
            "POST", "/v1/collections", json={"name": name, "ts_config": ts_config}
        )
        return result

    def list_documents(self, collection_id: str) -> list[Json]:
        page: Json = self._request(
            "GET", f"/v1/collections/{collection_id}/documents", params={"limit": 200}
        )
        items: list[Json] = page["items"]
        return items

    def get_document(self, document_id: str) -> Json:
        result: Json = self._request("GET", f"/v1/documents/{document_id}")
        return result

    def upload(self, collection_id: str, filename: str, content: bytes, mime_type: str) -> Json:
        result: Json = self._request(
            "POST",
            f"/v1/collections/{collection_id}/documents",
            files={"file": (filename, content, mime_type)},
        )
        return result

    def query(self, collection_id: str, question: str, mode: str, *, bypass_cache: bool) -> Json:
        body = {
            "collection_id": collection_id,
            "question": question,
            "mode": mode,
            "bypass_cache": bypass_cache,
        }
        # Skipping the cache needs the admin key (ADR-0015 addendum); it is also a client key.
        result: Json = self._request("POST", "/v1/query", admin=bypass_cache, json=body)
        return result

    def search(self, collection_id: str, query: str, mode: str, top_k: int | None) -> Json:
        body: Json = {"collection_id": collection_id, "query": query, "mode": mode}
        if top_k is not None:
            body["top_k"] = top_k
        result: Json = self._request("POST", "/v1/search", json=body)
        return result

    def metrics(self, window: str, collection_id: str | None) -> Json:
        params = {"window": window} | ({"collection_id": collection_id} if collection_id else {})
        result: Json = self._request("GET", "/v1/metrics", admin=True, params=params)
        return result


def _api_error(response: httpx.Response) -> ApiError:
    try:
        error = response.json()["error"]
        return ApiError(
            response.status_code, str(error["code"]), str(error["message"]), error.get("request_id")
        )
    except (ValueError, KeyError, TypeError):
        return ApiError(response.status_code, "http_error", response.reason_phrase or "error")
