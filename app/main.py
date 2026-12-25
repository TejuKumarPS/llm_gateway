"""LLM Gateway - FastAPI application entry point."""

import asyncio
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.admin import router as admin_router
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.metrics import router as metrics_router
from app.api.models import router as models_router
from app.core.config import (
    DEFAULT_ADMIN_TOKEN_PLACEHOLDER,
    CandidateConfig,
    ModelsConfig,
    PricingConfig,
    RoutingConfig,
    Settings,
    load_models_config,
    load_pricing_config,
    load_routing_config,
)
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging, get_logger
from app.core.middleware import RequestIDMiddleware
from app.core.redis_backoff import DatabaseBackoff, RedisBackoff
from app.core.tokens import count_text_tokens
from app.db.log_writer import DroppedLogsCounter, RequestLogWriter, _MonotonicCounter
from app.db.session import create_db_engine_and_sessionmaker
from app.metrics import GatewayMetrics
from app.pipeline.cache import ExactCache
from app.pipeline.circuit_breaker import CircuitBreaker, configured_candidates
from app.pipeline.ratelimit import FailOpenCounter, RPMRateLimiter
from app.pipeline.retry import ProviderRetryBudget
from app.pipeline.semantic_cache import (
    DeterministicFakeEmbedder,
    SemanticCache,
    SemanticEmbedder,
    SentenceTransformerEmbedder,
)


def create_app(
    settings: Settings | None = None,
    models_config: ModelsConfig | None = None,
    pricing_config: PricingConfig | None = None,
    routing_config: RoutingConfig | None = None,
    http_client: httpx.AsyncClient | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    redis_client: Redis | None = None,
    log_writer: RequestLogWriter | None = None,
    metrics: GatewayMetrics | None = None,
    exact_cache: ExactCache | None = None,
    semantic_cache: SemanticCache | None = None,
    retry_budget: ProviderRetryBudget | None = None,
    retry_clock: Callable[[], float] | None = None,
    retry_sleep: Callable[[float], Awaitable[None]] | None = None,
    retry_rng: Callable[[], float] | None = None,
    db_backoff: DatabaseBackoff | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    should_skip_candidate: Callable[[CandidateConfig], bool | Awaitable[bool]] | None = None,
) -> FastAPI:
    """Build and return the configured FastAPI application."""
    resolved_settings = settings or Settings()
    configure_logging(resolved_settings.log_level)

    if resolved_settings.admin_token == DEFAULT_ADMIN_TOKEN_PLACEHOLDER:
        get_logger(__name__).warning(
            "insecure_admin_token_placeholder",
            message=(
                "ADMIN_TOKEN is set to the .env.example placeholder; "
                "replace it with a strong random secret"
            ),
        )

    resolved_models = (
        models_config
        if models_config is not None
        else load_models_config(resolved_settings.models_config_path)
    )
    resolved_pricing = (
        pricing_config
        if pricing_config is not None
        else load_pricing_config(resolved_settings.pricing_config_path)
    )
    resolved_routing = (
        routing_config
        if routing_config is not None
        else load_routing_config(resolved_settings.routing_config_path)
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
                timeout=httpx.Timeout(
                    connect=resolved_settings.upstream_connect_timeout_seconds,
                    read=resolved_settings.upstream_ttft_timeout_seconds,
                    write=resolved_settings.upstream_ttft_timeout_seconds,
                    pool=resolved_settings.upstream_connect_timeout_seconds,
                ),
            )
        )
        application.state.http_client = client

        owns_db = session_factory is None
        db_engine = None
        if session_factory is not None:
            application.state.session_factory = session_factory
        else:
            db_engine, sf = create_db_engine_and_sessionmaker(
                resolved_settings.database_url,
                connect_timeout_seconds=resolved_settings.db_connect_timeout_seconds,
                command_timeout_seconds=resolved_settings.db_command_timeout_seconds,
            )
            application.state.db_engine = db_engine
            application.state.session_factory = sf

        owns_redis = redis_client is None
        r_client = (
            redis_client
            if redis_client is not None
            else Redis.from_url(
                resolved_settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
        )
        application.state.redis_client = r_client
        resolved_breaker.redis_client = r_client
        for cand in configured_candidates(resolved_models):
            resolved_metrics.record_circuit_state(
                provider=cand.provider, model=cand.model, state="closed"
            )

        writer = (
            log_writer
            if log_writer is not None
            else RequestLogWriter(
                application.state.session_factory,
                maxsize=resolved_settings.log_queue_maxsize,
                shutdown_timeout_seconds=resolved_settings.log_shutdown_timeout_seconds,
                dropped_counter=DroppedLogsCounter(on_inc=resolved_metrics.inc_log_dropped),
                failed_writes_counter=_MonotonicCounter(
                    on_inc=resolved_metrics.inc_log_write_failed
                ),
            )
        )
        application.state.log_writer = writer
        writer.start()

        sem_cache = application.state.semantic_cache
        if sem_cache is not None and sem_cache.enabled:
            if not sem_cache.embedder.is_loaded:
                try:
                    await asyncio.to_thread(sem_cache.embedder.load)
                except Exception as exc:
                    get_logger(__name__).error("semantic_embedder_load_failed", error=str(exc))
            await sem_cache.ensure_index(r_client)

        try:
            yield
        finally:
            await writer.stop()
            if owns_client:
                await client.aclose()
            if owns_redis:
                await r_client.aclose()
            if owns_db and db_engine is not None:
                await db_engine.dispose()

    application = FastAPI(
        title="LLM Gateway",
        description=(
            "A reverse-proxy gateway for LLM providers with caching, "
            "rate limiting and reliability."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    resolved_metrics = metrics or GatewayMetrics()
    redis_backoff = RedisBackoff(backoff_seconds=resolved_settings.redis_fail_backoff_seconds)
    resolved_db_backoff = db_backoff or DatabaseBackoff(
        backoff_seconds=resolved_settings.db_fail_backoff_seconds
    )
    application.state.settings = resolved_settings
    application.state.models_config = resolved_models
    application.state.pricing_config = resolved_pricing
    application.state.routing_config = resolved_routing
    application.state.metrics = resolved_metrics
    application.state.redis_backoff = redis_backoff
    application.state.db_backoff = resolved_db_backoff
    application.state.rate_limiter = RPMRateLimiter(
        fail_open_counter=FailOpenCounter(on_inc=resolved_metrics.inc_rate_limit_fail_open),
        backoff=redis_backoff,
    )
    application.state.exact_cache = exact_cache or ExactCache(
        ttl_seconds=resolved_settings.cache_ttl_seconds,
        max_entries=resolved_settings.cache_max_entries,
        max_entry_bytes=resolved_settings.cache_max_entry_bytes,
        backoff=redis_backoff,
    )
    resolved_retry_clock = retry_clock or time.monotonic
    application.state.retry_clock = resolved_retry_clock
    application.state.retry_sleep = retry_sleep or asyncio.sleep
    application.state.retry_rng = retry_rng or random.random
    application.state.retry_budget = retry_budget or ProviderRetryBudget(
        ratio=resolved_settings.upstream_retry_budget_ratio,
        window_seconds=resolved_settings.upstream_retry_budget_window_seconds,
        min_allowance=resolved_settings.upstream_retry_budget_min_allowance,
        clock=resolved_retry_clock,
    )
    resolved_breaker = circuit_breaker or CircuitBreaker(
        enabled=resolved_settings.circuit_enabled,
        failure_threshold=resolved_settings.circuit_failure_threshold,
        error_rate_threshold=resolved_settings.circuit_error_rate_threshold,
        window_size=resolved_settings.circuit_window_size,
        min_samples=resolved_settings.circuit_min_samples,
        open_seconds=resolved_settings.circuit_open_seconds,
        probe_timeout_seconds=resolved_settings.circuit_probe_timeout_seconds,
        window_attempt_timeout_seconds=resolved_settings.upstream_candidate_timeout_seconds,
        redis_client=redis_client,
        redis_backoff=redis_backoff,
        metrics=resolved_metrics,
    )
    application.state.circuit_breaker = resolved_breaker
    application.state.should_skip_candidate = (
        should_skip_candidate or resolved_breaker.should_skip_candidate
    )
    if semantic_cache is not None:
        resolved_semantic_cache = semantic_cache
    else:
        embedder: SemanticEmbedder
        if resolved_settings.semantic_embedder_backend == "fake":
            embedder = DeterministicFakeEmbedder(
                dim=resolved_settings.semantic_embedding_dim,
                max_input_tokens=resolved_settings.semantic_max_input_tokens,
                max_concurrency=resolved_settings.semantic_embed_concurrency,
            )
        else:
            embedder = SentenceTransformerEmbedder(
                model_name=resolved_settings.semantic_model_name,
                dim=resolved_settings.semantic_embedding_dim,
                max_input_tokens=resolved_settings.semantic_max_input_tokens,
                max_concurrency=resolved_settings.semantic_embed_concurrency,
            )
        resolved_semantic_cache = SemanticCache(
            embedder=embedder,
            threshold=resolved_settings.semantic_threshold,
            ttl_seconds=resolved_settings.cache_ttl_seconds,
            max_entries=resolved_settings.semantic_max_entries,
            max_entry_bytes=resolved_settings.cache_max_entry_bytes,
            index_name=resolved_settings.semantic_index_name,
            key_prefix=resolved_settings.semantic_key_prefix,
            redis_backoff=redis_backoff,
            embed_backoff=RedisBackoff(backoff_seconds=resolved_settings.redis_fail_backoff_seconds),
            enabled=resolved_settings.semantic_cache_enabled,
        )
    application.state.semantic_cache = resolved_semantic_cache
    if log_writer is not None:
        application.state.log_writer = log_writer
    if http_client is not None:
        application.state.http_client = http_client
    if session_factory is not None:
        application.state.session_factory = session_factory
    if redis_client is not None:
        application.state.redis_client = redis_client

    application.add_middleware(RequestIDMiddleware)
    register_error_handlers(application)
    application.include_router(health_router)
    application.include_router(metrics_router)
    application.include_router(models_router)
    application.include_router(chat_router)
    application.include_router(admin_router)
    return application


app = create_app()
