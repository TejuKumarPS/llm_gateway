"""Provider adapter interface, stream handle, and provider-level error type."""

import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import UTC
from email.utils import parsedate_to_datetime
from typing import Any


def parse_retry_after(header_value: str | None, *, now_epoch: float | None = None) -> float | None:
    """Parse an HTTP `Retry-After` header (seconds or HTTP-date) into seconds >= 0, or None."""
    if header_value is None:
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None
    try:
        delay = float(cleaned)
        if delay != delay:  # NaN guard
            return None
        return max(0.0, delay)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ref = time.time() if now_epoch is None else now_epoch
    return max(0.0, dt.timestamp() - ref)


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
        retry_after_seconds: float | None = None,
        timeout_kind: str | None = None,
        error_reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.upstream_error = upstream_error
        self.retry_after_seconds = retry_after_seconds
        self.timeout_kind = timeout_kind
        self.error_reason = error_reason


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
        self, payload: dict[str, Any], *, timeout: Any = None
    ) -> dict[str, Any]:
        """Send a non-streaming chat completion request and return the OpenAI-shaped JSON dict."""

    @abstractmethod
    async def stream_chat_completion(
        self, payload: dict[str, Any], *, timeout: Any = None
    ) -> UpstreamStream:
        """Open a streaming chat completion request and return an `UpstreamStream`."""
