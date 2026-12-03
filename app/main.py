"""LLM Gateway - FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.models import router as models_router
from app.core.config import ModelsConfig, Settings, load_models_config
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestIDMiddleware
from app.core.tokens import count_text_tokens


def create_app(
    settings: Settings | None = None,
    models_config: ModelsConfig | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build and return the configured FastAPI application."""
    resolved_settings = settings or Settings()
    configure_logging(resolved_settings.log_level)

    resolved_models = (
        models_config
        if models_config is not None
        else load_models_config(resolved_settings.models_config_path)
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        count_text_tokens("warmup")
        owns_client = http_client is None
        client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
                timeout=httpx.Timeout(connect=3.0, read=60.0, write=15.0, pool=5.0),
            )
        )
        application.state.http_client = client
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    application = FastAPI(
        title="LLM Gateway",
        description=(
            "A reverse-proxy gateway for LLM providers with caching, "
            "rate limiting and reliability."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.state.models_config = resolved_models
    if http_client is not None:
        application.state.http_client = http_client

    application.add_middleware(RequestIDMiddleware)
    register_error_handlers(application)
    application.include_router(health_router)
    application.include_router(models_router)
    application.include_router(chat_router)
    return application


app = create_app()
