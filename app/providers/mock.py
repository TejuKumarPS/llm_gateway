"""Mock LLM provider adapter."""

import httpx

from app.providers.openai_compat import OpenAICompatProvider


def _normalize_v1_url(base_url: str) -> str:
    clean = base_url.rstrip("/")
    return clean if clean.endswith("/v1") else f"{clean}/v1"


class MockProvider(OpenAICompatProvider):
    """Adapter for the local `mock_llm` service."""

    def __init__(self, base_url: str, client: httpx.AsyncClient, *, name: str = "mock") -> None:
        super().__init__(
            name=name,
            base_url=_normalize_v1_url(base_url),
            client=client,
            api_key=None,
        )
