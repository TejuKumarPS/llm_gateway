"""Provider adapter factory and exports."""

import httpx

from app.core.config import Settings
from app.core.errors import BadRequestError, UpstreamError
from app.providers.base import BaseProvider, ProviderError, UpstreamStream
from app.providers.mock import MockProvider
from app.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "BaseProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "ProviderError",
    "UpstreamStream",
    "build_provider",
]


def build_provider(
    provider_name: str,
    settings: Settings,
    client: httpx.AsyncClient,
    *,
    base_url_override: str | None = None,
) -> BaseProvider:
    """Instantiate a provider adapter for `provider_name` using the shared HTTP client."""
    if provider_name == "mock":
        return MockProvider(
            base_url=base_url_override or settings.mock_base_url,
            client=client,
            name="mock",
        )

    if provider_name == "mock_b":
        return MockProvider(
            base_url=base_url_override or settings.mock_b_base_url,
            client=client,
            name="mock_b",
        )

    if provider_name == "openai":
        if not settings.provider_openai_api_key:
            raise UpstreamError(
                "API key is not configured for provider 'openai'",
                code="provider_not_configured",
            )
        return OpenAICompatProvider(
            name="openai",
            base_url=base_url_override or settings.provider_openai_base_url,
            client=client,
            api_key=settings.provider_openai_api_key,
        )

    if provider_name == "groq":
        if not settings.provider_groq_api_key:
            raise UpstreamError(
                "API key is not configured for provider 'groq'",
                code="provider_not_configured",
            )
        return OpenAICompatProvider(
            name="groq",
            base_url=base_url_override or settings.provider_groq_base_url,
            client=client,
            api_key=settings.provider_groq_api_key,
        )

    if base_url_override:
        return OpenAICompatProvider(
            name=provider_name,
            base_url=base_url_override,
            client=client,
        )

    raise BadRequestError(
        f"Unsupported provider '{provider_name}'",
        code="unsupported_provider",
        param="model",
    )
