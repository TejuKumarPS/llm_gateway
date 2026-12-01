"""LLM Gateway - FastAPI application entry point."""

from fastapi import FastAPI

from app.api.health import router as health_router
from app.core.config import ModelsConfig, Settings, load_models_config
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestIDMiddleware


def create_app(
    settings: Settings | None = None,
    models_config: ModelsConfig | None = None,
) -> FastAPI:
    """Build and return the configured FastAPI application."""
    resolved_settings = settings or Settings()
    configure_logging(resolved_settings.log_level)

    resolved_models = (
        models_config
        if models_config is not None
        else load_models_config(resolved_settings.models_config_path)
    )

    application = FastAPI(
        title="LLM Gateway",
        description=(
            "A reverse-proxy gateway for LLM providers with caching, "
            "rate limiting and reliability."
        ),
        version="0.1.0",
    )
    application.state.settings = resolved_settings
    application.state.models_config = resolved_models

    application.add_middleware(RequestIDMiddleware)
    register_error_handlers(application)
    application.include_router(health_router)
    return application


app = create_app()
