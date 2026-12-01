"""LLM Gateway - FastAPI application entry point."""

from fastapi import FastAPI

from app.api.health import router as health_router


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""
    application = FastAPI(
        title="LLM Gateway",
        description=(
            "A reverse-proxy gateway for LLM providers with caching, "
            "rate limiting and reliability."
        ),
        version="0.1.0",
    )
    application.include_router(health_router)
    return application


app = create_app()
