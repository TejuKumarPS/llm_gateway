"""Prometheus metrics definitions and bounded-cardinality label helpers."""

from collections.abc import Iterator
from contextlib import contextmanager

import structlog
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from app.core.config import ModelsConfig
from app.pipeline.router import ROUTE_REASONS
from app.pipeline.semantic_guard import GUARD_REJECTION_REASONS

logger = structlog.get_logger(__name__)

OVERHEAD_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.005,
    0.0075,
    0.01,
    0.02,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
)

DURATION_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    20.0,
    30.0,
    45.0,
    60.0,
)

_KNOWN_PROVIDERS = frozenset({"mock", "mock_b", "openai", "groq", "none"})
_KNOWN_CACHE_STATUSES = frozenset({"HIT-EXACT", "HIT-SEMANTIC", "MISS", "BYPASS"})
_KNOWN_RATE_LIMIT_REASONS = frozenset({"rpm", "tpm", "both", "budget"})
_KNOWN_RETRY_REASONS = frozenset({"connect_error", "timeout", "429", "5xx", "unknown"})
_KNOWN_FALLBACK_REASONS = frozenset(
    {
        "connect_error",
        "timeout",
        "429",
        "5xx",
        "401",
        "403",
        "404",
        "config_error",
        "circuit_open",
        "unknown",
    }
)
_KNOWN_TIMEOUT_TYPES = frozenset({"connect", "ttft", "idle", "total"})
_KNOWN_DB_COMPONENTS = frozenset({"auth", "admin", "readyz"})
_KNOWN_DB_ERROR_REASONS = frozenset({"timeout", "connect_error", "unavailable"})
_KNOWN_CIRCUIT_STATES = frozenset({"closed", "half_open", "open"})
_CIRCUIT_STATE_CODE: dict[str, int] = {"closed": 0, "half_open": 1, "open": 2}
_KNOWN_CIRCUIT_PROBE_RESULTS = frozenset({"success", "failure"})
_KNOWN_UPSTREAM_ERROR_TYPES = frozenset(
    {
        "upstream_error",
        "gateway_timeout",
        "bad_request",
        "invalid_request",
        "upstream_auth_error",
        "provider_not_configured",
        "stream_interrupted",
        "stream_incomplete",
        "missing_done",
    }
)


def sanitize_model_label(requested_model: str | None, models_config: ModelsConfig) -> str:
    """Map known configured model aliases to themselves and any unknown string to `'unknown'`."""
    if requested_model and models_config.get_alias(requested_model) is not None:
        return requested_model
    return "unknown"


def sanitize_provider_label(provider_name: str | None, models_config: ModelsConfig) -> str:
    """Restrict `provider` label to configured providers, `'none'`, or `'unknown'`."""
    if not provider_name:
        return "none"
    if provider_name in _KNOWN_PROVIDERS or provider_name in models_config.providers:
        return provider_name
    for alias in models_config.aliases.values():
        if any(c.provider == provider_name for c in alias.candidates):
            return provider_name
    return "unknown"


def sanitize_cache_label(cache_status: str | None) -> str:
    """Restrict `cache` label to valid spec cache status values."""
    if cache_status in _KNOWN_CACHE_STATUSES:
        return cache_status
    return "BYPASS"


def sanitize_tier_label(tier: str | None, models_config: ModelsConfig) -> str:
    """Restrict `tier` label to configured tier names/aliases or `'unknown'`."""
    if not tier:
        return "unknown"
    known_tiers: set[str] = {"cheap", "strong"}
    for alias in models_config.aliases.values():
        known_tiers.update(alias.tiers.keys())
    if tier in known_tiers or tier in models_config.aliases:
        return tier
    return "unknown"


@contextmanager
def _safe_record(metric_name: str) -> Iterator[None]:
    """Catch and log any metrics error so telemetry never breaks a client request."""
    try:
        yield
    except Exception as exc:
        logger.warning("metrics_record_failed", metric=metric_name, error=str(exc))


class GatewayMetrics:
    """Per-app Prometheus metrics registry implementing spec section 10."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests_total = Counter(
            "gw_requests_total",
            "Total gateway requests by HTTP status, cache status, provider, and model alias.",
            labelnames=("status", "cache", "provider", "model"),
            registry=self.registry,
        )
        self.request_duration_seconds = Histogram(
            "gw_request_duration_seconds",
            "End-to-end request duration in seconds.",
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        self.overhead_seconds = Histogram(
            "gw_overhead_seconds",
            "Gateway processing overhead excluding upstream latency in seconds.",
            buckets=OVERHEAD_BUCKETS,
            registry=self.registry,
        )
        self.ttfb_seconds = Histogram(
            "gw_ttfb_seconds",
            "Time to first response byte/chunk for streaming responses in seconds.",
            buckets=DURATION_BUCKETS,
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "gw_tokens_total",
            "Total tokens processed by direction (prompt/completion) and model alias.",
            labelnames=("direction", "model"),
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "gw_cost_usd_total",
            "Total computed/virtual USD cost by model alias.",
            labelnames=("model",),
            registry=self.registry,
        )
        self.rate_limited_total = Counter(
            "gw_rate_limited_total",
            "Total rate-limited or over-budget requests by rejection reason.",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.circuit_state = Gauge(
            "gw_circuit_state",
            "Circuit breaker state per (provider, model): 0=closed, 1=half_open, 2=open.",
            labelnames=("provider", "model"),
            registry=self.registry,
        )
        self.circuit_transitions_total = Counter(
            "gw_circuit_transitions_total",
            "Total circuit breaker state transitions per (provider, model).",
            labelnames=("provider", "model", "from_state", "to_state"),
            registry=self.registry,
        )
        self.circuit_skipped_total = Counter(
            "gw_circuit_skipped_total",
            "Total candidate requests skipped because circuit was open or probe active.",
            labelnames=("provider", "model"),
            registry=self.registry,
        )
        self.circuit_probe_total = Counter(
            "gw_circuit_probe_total",
            "Total half-open circuit breaker probes completed by result.",
            labelnames=("provider", "model", "result"),
            registry=self.registry,
        )
        self.circuit_redis_errors_total = Counter(
            "gw_circuit_redis_errors_total",
            "Total Redis errors encountered by the circuit breaker while failing open.",
            registry=self.registry,
        )
        self.upstream_errors_total = Counter(
            "gw_upstream_errors_total",
            "Total upstream provider errors by provider and bounded error type.",
            labelnames=("provider", "type"),
            registry=self.registry,
        )

        # Internal resilience & backpressure counters (S10 & S12)
        self.log_dropped_total = Counter(
            "gw_log_dropped_total",
            "Total request log entries dropped because the async log queue was full.",
            registry=self.registry,
        )
        self.log_write_failed_total = Counter(
            "gw_log_write_failed_total",
            "Total request log entries dropped after Postgres batch write retries exhausted.",
            registry=self.registry,
        )
        self.rate_limit_fail_open_total = Counter(
            "gw_rate_limit_fail_open_total",
            "Total requests admitted via rate-limiter fail-open while Redis was unavailable.",
            registry=self.registry,
        )
        self.semantic_guard_rejected_total = Counter(
            "gw_semantic_guard_rejected_total",
            "Total semantic cache matches rejected by the semantic guard.",
            labelnames=("reason",),
            registry=self.registry,
        )
        self.retries_total = Counter(
            "gw_retries_total",
            "Total upstream retry attempts by sanitized provider and bounded reason.",
            labelnames=("provider", "reason"),
            registry=self.registry,
        )
        self.timeouts_total = Counter(
            "gw_timeouts_total",
            "Total upstream timeouts by timeout phase type (connect, ttft, idle, total).",
            labelnames=("type",),
            registry=self.registry,
        )
        self.retry_budget_exhausted_total = Counter(
            "gw_retry_budget_exhausted_total",
            "Total retryable failures skipped because per-provider retry budget was exhausted.",
            labelnames=("provider",),
            registry=self.registry,
        )
        self.fallbacks_total = Counter(
            "gw_fallbacks_total",
            "Total fallback transitions across candidates by provider pair and bounded reason.",
            labelnames=("from_provider", "to_provider", "reason"),
            registry=self.registry,
        )
        self.attempts_per_request = Histogram(
            "gw_attempts_per_request",
            "Total upstream attempts per client request across retries and fallbacks.",
            buckets=(1, 2, 3, 4, 5, 6),
            registry=self.registry,
        )
        self.db_errors_total = Counter(
            "gw_db_errors_total",
            "Total Postgres connectivity or timeout errors by component and bounded reason.",
            labelnames=("component", "reason"),
            registry=self.registry,
        )
        self.db_backoff_skipped_total = Counter(
            "gw_db_backoff_skipped_total",
            "Total uncached database lookups short-circuited during active DB failure backoff.",
            labelnames=("component",),
            registry=self.registry,
        )
        self.routed_total = Counter(
            "gw_routed_total",
            "Total routed requests by tier and bounded routing reason.",
            labelnames=("tier", "reason"),
            registry=self.registry,
        )

    def record_request(
        self,
        *,
        status: int,
        cache: str,
        provider: str,
        model: str,
        duration_seconds: float,
        overhead_seconds: float | None = None,
    ) -> None:
        """Record request count, total duration, and optional gateway overhead."""
        with _safe_record("gw_requests_total"):
            self.requests_total.labels(
                status=str(status),
                cache=sanitize_cache_label(cache),
                provider=provider,
                model=model,
            ).inc()
        with _safe_record("gw_request_duration_seconds"):
            self.request_duration_seconds.observe(max(0.0, duration_seconds))
        if overhead_seconds is not None:
            with _safe_record("gw_overhead_seconds"):
                self.overhead_seconds.observe(max(0.0, overhead_seconds))

    def record_ttfb(self, ttfb_seconds: float) -> None:
        """Record streaming time-to-first-byte/chunk."""
        with _safe_record("gw_ttfb_seconds"):
            self.ttfb_seconds.observe(max(0.0, ttfb_seconds))

    def record_tokens(self, *, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        """Record prompt and completion token counts."""
        with _safe_record("gw_tokens_total"):
            if prompt_tokens > 0:
                self.tokens_total.labels(direction="prompt", model=model).inc(prompt_tokens)
            if completion_tokens > 0:
                self.tokens_total.labels(direction="completion", model=model).inc(
                    completion_tokens
                )

    def record_cost(self, *, model: str, cost_usd: float) -> None:
        """Record virtual or list USD cost for a model alias."""
        if cost_usd > 0:
            with _safe_record("gw_cost_usd_total"):
                self.cost_usd_total.labels(model=model).inc(cost_usd)

    def record_rate_limited(self, *, reason: str) -> None:
        """Record a 429 rate-limit rejection by bounded reason."""
        bounded_reason = reason if reason in _KNOWN_RATE_LIMIT_REASONS else "unknown"
        with _safe_record("gw_rate_limited_total"):
            self.rate_limited_total.labels(reason=bounded_reason).inc()

    def record_upstream_error(self, *, provider: str, error_type: str | None) -> None:
        """Record an upstream provider failure by provider and bounded error type."""
        bounded_type = error_type if error_type in _KNOWN_UPSTREAM_ERROR_TYPES else "unknown"
        with _safe_record("gw_upstream_errors_total"):
            self.upstream_errors_total.labels(provider=provider, type=bounded_type).inc()

    def inc_log_dropped(self, amount: int = 1) -> None:
        """Increment Prometheus dropped-logs counter."""
        if amount > 0:
            with _safe_record("gw_log_dropped_total"):
                self.log_dropped_total.inc(amount)

    def inc_log_write_failed(self, amount: int = 1) -> None:
        """Increment Prometheus failed-log-writes counter."""
        if amount > 0:
            with _safe_record("gw_log_write_failed_total"):
                self.log_write_failed_total.inc(amount)

    def inc_rate_limit_fail_open(self, amount: int = 1) -> None:
        """Increment Prometheus rate-limiter fail-open counter."""
        if amount > 0:
            with _safe_record("gw_rate_limit_fail_open_total"):
                self.rate_limit_fail_open_total.inc(amount)

    def record_semantic_guard_rejected(self, *, reason: str) -> None:
        """Increment Prometheus semantic guard rejection counter by bounded reason."""
        bounded_reason = reason if reason in GUARD_REJECTION_REASONS else "unknown"
        with _safe_record("gw_semantic_guard_rejected_total"):
            self.semantic_guard_rejected_total.labels(reason=bounded_reason).inc()

    def record_retry(self, *, provider: str, reason: str) -> None:
        """Increment Prometheus upstream retry counter by sanitized provider & bounded reason."""
        bounded_reason = reason if reason in _KNOWN_RETRY_REASONS else "unknown"
        with _safe_record("gw_retries_total"):
            self.retries_total.labels(provider=provider, reason=bounded_reason).inc()

    def record_timeout(self, *, timeout_type: str) -> None:
        """Increment Prometheus timeout counter by bounded timeout phase type."""
        if timeout_type not in _KNOWN_TIMEOUT_TYPES:
            return
        with _safe_record("gw_timeouts_total"):
            self.timeouts_total.labels(type=timeout_type).inc()

    def record_retry_budget_exhausted(self, *, provider: str) -> None:
        """Increment Prometheus retry budget exhausted counter for a sanitized provider."""
        with _safe_record("gw_retry_budget_exhausted_total"):
            self.retry_budget_exhausted_total.labels(provider=provider).inc()

    def record_fallback(
        self,
        *,
        from_provider: str,
        to_provider: str,
        reason: str,
    ) -> None:
        """Increment Prometheus fallback counter with bounded provider and reason labels."""
        bounded_reason = reason if reason in _KNOWN_FALLBACK_REASONS else "unknown"
        with _safe_record("gw_fallbacks_total"):
            self.fallbacks_total.labels(
                from_provider=from_provider,
                to_provider=to_provider,
                reason=bounded_reason,
            ).inc()

    def record_attempts(self, attempts: int) -> None:
        """Observe total upstream attempt count for a single client request."""
        with _safe_record("gw_attempts_per_request"):
            self.attempts_per_request.observe(max(0, attempts))

    def record_db_error(self, *, component: str, reason: str) -> None:
        """Increment Postgres error counter with bounded component and reason labels."""
        bounded_component = component if component in _KNOWN_DB_COMPONENTS else "unknown"
        bounded_reason = reason if reason in _KNOWN_DB_ERROR_REASONS else "unavailable"
        with _safe_record("gw_db_errors_total"):
            self.db_errors_total.labels(
                component=bounded_component, reason=bounded_reason
            ).inc()

    def record_db_backoff_skipped(self, *, component: str) -> None:
        """Increment counter for DB lookups skipped during active DB failure backoff."""
        bounded_component = component if component in _KNOWN_DB_COMPONENTS else "unknown"
        with _safe_record("gw_db_backoff_skipped_total"):
            self.db_backoff_skipped_total.labels(component=bounded_component).inc()

    def record_circuit_state(self, *, provider: str, model: str, state: str) -> None:
        """Set observed circuit state gauge (0=closed, 1=half_open, 2=open)."""
        code = _CIRCUIT_STATE_CODE.get(state)
        if code is None:
            return
        with _safe_record("gw_circuit_state"):
            self.circuit_state.labels(provider=provider, model=model).set(code)

    def record_circuit_transition(
        self, *, provider: str, model: str, from_state: str, to_state: str
    ) -> None:
        """Increment circuit breaker state transition counter with bounded state labels."""
        if from_state not in _KNOWN_CIRCUIT_STATES or to_state not in _KNOWN_CIRCUIT_STATES:
            return
        with _safe_record("gw_circuit_transitions_total"):
            self.circuit_transitions_total.labels(
                provider=provider,
                model=model,
                from_state=from_state,
                to_state=to_state,
            ).inc()

    def record_circuit_skipped(self, *, provider: str, model: str) -> None:
        """Increment counter for candidate skips due to an open circuit or active probe."""
        with _safe_record("gw_circuit_skipped_total"):
            self.circuit_skipped_total.labels(provider=provider, model=model).inc()

    def record_circuit_probe(self, *, provider: str, model: str, result: str) -> None:
        """Increment half-open probe outcome counter with bounded result label."""
        bounded_result = result if result in _KNOWN_CIRCUIT_PROBE_RESULTS else "failure"
        with _safe_record("gw_circuit_probe_total"):
            self.circuit_probe_total.labels(
                provider=provider, model=model, result=bounded_result
            ).inc()

    def inc_circuit_redis_error(self, amount: int = 1) -> None:
        """Increment circuit breaker Redis error counter."""
        if amount > 0:
            with _safe_record("gw_circuit_redis_errors_total"):
                self.circuit_redis_errors_total.inc(amount)

    def record_routed(self, *, tier: str, reason: str) -> None:
        """Increment `gw_routed_total` with bounded tier and route reason labels."""
        bounded_reason = reason if reason in ROUTE_REASONS else "default"
        with _safe_record("gw_routed_total"):
            self.routed_total.labels(tier=tier, reason=bounded_reason).inc()
