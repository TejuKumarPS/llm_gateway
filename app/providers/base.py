"""Provider adapter interface, stream handle, and provider-level error type."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


class ProviderError(Exception):
    """Error raised by a provider adapter when an upstream call fails."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int = 502,
        retryable: bool = False,
        upstream_error: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.upstream_error = upstream_error


class UpstreamStream(ABC):
    """Handle to an open upstream byte stream that can be iterated and closed."""

    @abstractmethod
    def iter_bytes(self) -> AsyncIterator[bytes]:
        """Yield response byte chunks as they arrive from the upstream provider."""

    @abstractmethod
    async def aclose(self) -> None:
        """Close and cancel the underlying upstream HTTP stream."""


class BaseProvider(ABC):
    """Abstract interface all LLM provider adapters implement."""

    name: str

    @abstractmethod
    async def chat_completion(
        self, payload: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        """Send a non-streaming chat completion request and return the OpenAI-shaped JSON dict."""

    @abstractmethod
    async def stream_chat_completion(
        self, payload: dict[str, Any], *, timeout: float | None = None
    ) -> UpstreamStream:
        """Open a streaming chat completion request and return an `UpstreamStream`."""
