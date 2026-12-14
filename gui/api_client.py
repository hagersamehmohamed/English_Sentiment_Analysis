"""HTTP client for communicating safely with the FastAPI backend."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from gui import sanitize_windows_sslkeylogfile

sanitize_windows_sslkeylogfile()

import httpx  # noqa: E402

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"


def get_api_base_url(override: Optional[str] = None) -> str:
    """Return configured FastAPI base URL without a trailing slash."""
    raw = override if override is not None else os.environ.get("SENTIMENT_API_URL", DEFAULT_API_BASE_URL)
    cleaned = str(raw or DEFAULT_API_BASE_URL).strip().rstrip("/")
    return cleaned or DEFAULT_API_BASE_URL


@dataclass
class APIResult:
    """Structured result returned by SentimentAPIClient methods."""

    ok: bool
    data: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    status_code: Optional[int] = None


class SentimentAPIClient:
    """Thin, defensive HTTP client for the Sentiment Analysis FastAPI backend."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = get_api_base_url(base_url)
        self.timeout = timeout
        self.transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self.transport,
        )

    def _parse_response(self, resp: httpx.Response) -> APIResult:
        content_type = resp.headers.get("content-type", "").lower()
        body_text = resp.text or ""
        stripped = body_text.lstrip()

        if stripped.startswith("<") or ("text/html" in content_type and "application/json" not in content_type):
            snippet = stripped[:160].replace("\n", " ")
            return APIResult(
                ok=False,
                status_code=resp.status_code,
                error=(
                    f"Server returned an HTML response instead of JSON "
                    f"(HTTP {resp.status_code}, content-type='{content_type or 'unknown'}'). "
                    f"Verify the API URL ({self.base_url}) and backend logs. Preview: {snippet}"
                ),
            )

        if "application/json" not in content_type and not stripped.startswith(("{", "[")):
            return APIResult(
                ok=False,
                status_code=resp.status_code,
                error=(
                    f"Unexpected non-JSON server response "
                    f"(HTTP {resp.status_code}, content-type='{content_type or 'unknown'}')."
                ),
            )

        try:
            parsed = json.loads(body_text)
        except (json.JSONDecodeError, ValueError) as exc:
            return APIResult(
                ok=False,
                status_code=resp.status_code,
                error=f"Could not parse JSON response from server (HTTP {resp.status_code}): {exc}",
            )

        if not isinstance(parsed, dict):
            return APIResult(
                ok=False,
                status_code=resp.status_code,
                error=f"Unexpected JSON payload shape from server (HTTP {resp.status_code}).",
            )

        if resp.is_error:
            msg = parsed.get("message") or parsed.get("detail") or f"HTTP {resp.status_code} error."
            return APIResult(
                ok=False,
                data=parsed,
                status_code=resp.status_code,
                error=f"API error (HTTP {resp.status_code}): {msg}",
            )

        return APIResult(ok=True, data=parsed, status_code=resp.status_code)

    def _request(self, method: str, path: str, **kwargs: Any) -> APIResult:
        try:
            with self._client() as client:
                resp = client.request(method, path, **kwargs)
        except httpx.ConnectError:
            return APIResult(
                ok=False,
                error=(
                    f"Could not connect to FastAPI backend at {self.base_url}. "
                    "Ensure the API server is running."
                ),
            )
        except httpx.TimeoutException:
            return APIResult(
                ok=False,
                error=f"Request to {self.base_url}{path} timed out after {self.timeout:.0f}s.",
            )
        except httpx.HTTPError as exc:
            return APIResult(
                ok=False,
                error=f"HTTP client error communicating with {self.base_url}{path}: {exc}",
            )

        return self._parse_response(resp)

    def check_health(self) -> APIResult:
        return self._request("GET", "/health")

    def fetch_models(self, include_unavailable: bool = False) -> APIResult:
        path = "/models?include_unavailable=true" if include_unavailable else "/models"
        return self._request("GET", path)

    def predict(self, text: str, model: str) -> APIResult:
        return self._request("POST", "/predict", json={"text": text, "model": model})

    def explain(
        self,
        text: str,
        model: str,
        num_features: int = 8,
        num_samples: Optional[int] = None,
    ) -> APIResult:
        payload: dict[str, Any] = {
            "text": text,
            "model": model,
            "num_features": num_features,
        }
        if num_samples is not None:
            payload["num_samples"] = num_samples
        return self._request("POST", "/explain", json=payload)
