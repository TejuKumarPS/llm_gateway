"""OpenAI-compatible HTTP provider adapter backed by a shared httpx.AsyncClient."""

import json
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from typing import Any

import httpx

from app.providers.base import BaseProvider, ProviderError, UpstreamStream


def _build_http_error(provider_name: str, status_code: int, raw_body: bytes) -> ProviderError:
    """Parse an upstream HTTP error body into a `ProviderError`."""
    upstream_body: dict[str, Any] | None = None
    message = f"Provider '{provider_name}' returned HTTP {status_code}"
    text = raw_body.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            upstream_body = parsed
            err = parsed.get("error")
            if isinstance(err, dict) and isinstance(err.get("message"), str):
                message = err["message"]
    except ValueError:
        if text:
            message = f"{message}: {text[:200]}"

    retryable = status_code == 429 or status_code >= 500
    return ProviderError(
        message,
        provider=provider_name,
        status_code=status_code,
        retryable=retryable,
        upstream_error=upstream_body,
    )


class HttpxUpstreamStream(UpstreamStream):
    """`UpstreamStream` wrapping an open `httpx.AsyncClient.stream` response."""

    def __init__(
        self,
        stream_cm: AbstractAsyncContextManager[httpx.Response],
        response: httpx.Response,
        provider_name: str,
    ) -> None:
        self._stream_cm = stream_cm
        self._response = response
        self._provider_name = provider_name
        self._closed = False

    async def iter_bytes(self) -> AsyncIterator[bytes]:
        """Yield byte chunks from the upstream response."""
        try:
            async for chunk in self._response.aiter_bytes():
                yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream stream from '{self._provider_name}' timed out",
                provider=self._provider_name,
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Upstream stream from '{self._provider_name}' failed: {exc}",
                provider=self._provider_name,
                status_code=502,
                retryable=True,
            ) from exc

    async def aclose(self) -> None:
        """Close the upstream response context manager (idempotent)."""
        if self._closed:
            return
        self._closed = True
        await self._stream_cm.__aexit__(None, None, None)


class OpenAICompatProvider(BaseProvider):
    """Adapter for any provider exposing an OpenAI `/chat/completions` endpoint."""

    def __init__(
        self,
        name: str,
        base_url: str,
        client: httpx.AsyncClient,
        api_key: str | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.client = client
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def chat_completion(
        self, payload: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        """POST `/chat/completions` to the upstream provider and return parsed JSON."""
        url = f"{self.base_url}/chat/completions"
        try:
            response = await self.client.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' timed out",
                provider=self.name,
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Upstream request to '{self.name}' failed: {exc}",
                provider=self.name,
                status_code=502,
                retryable=True,
            ) from exc

        if response.status_code >= 400:
            raise _build_http_error(self.name, response.status_code, response.content)

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                f"Provider '{self.name}' returned invalid JSON",
                provider=self.name,
                status_code=502,
                retryable=False,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                f"Provider '{self.name}' returned non-object JSON payload",
                provider=self.name,
                status_code=502,
                retryable=False,
            )

        return data

    async def stream_chat_completion(
        self, payload: dict[str, Any], *, timeout: float | None = None
    ) -> UpstreamStream:
        """Open a streaming POST `/chat/completions` request and validate initial status."""
        url = f"{self.base_url}/chat/completions"
        stream_cm = self.client.stream(
            "POST",
            url,
            json=payload,
            headers=self._headers(),
            timeout=timeout,
        )
        try:
            response = await stream_cm.__aenter__()
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream provider '{self.name}' timed out",
                provider=self.name,
                status_code=504,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Upstream request to '{self.name}' failed: {exc}",
                provider=self.name,
                status_code=502,
                retryable=True,
            ) from exc

        if response.status_code >= 400:
            try:
                raw_err = await response.aread()
            finally:
                await stream_cm.__aexit__(None, None, None)
            raise _build_http_error(self.name, response.status_code, raw_err)

        return HttpxUpstreamStream(stream_cm, response, self.name)
