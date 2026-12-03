"""OpenAI-compatible HTTP provider adapter backed by a shared httpx.AsyncClient."""

from typing import Any

import httpx

from app.providers.base import BaseProvider, ProviderError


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
            upstream_body: dict[str, Any] | None = None
            message = f"Provider '{self.name}' returned HTTP {response.status_code}"
            try:
                parsed = response.json()
                if isinstance(parsed, dict):
                    upstream_body = parsed
                    err = parsed.get("error")
                    if isinstance(err, dict) and isinstance(err.get("message"), str):
                        message = err["message"]
            except ValueError:
                if response.text:
                    message = f"{message}: {response.text[:200]}"

            retryable = response.status_code == 429 or response.status_code >= 500
            raise ProviderError(
                message,
                provider=self.name,
                status_code=response.status_code,
                retryable=retryable,
                upstream_error=upstream_body,
            )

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
