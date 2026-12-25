"""Application configuration, models.yaml loader, and pricing.yaml loader."""

from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ADMIN_TOKEN_PLACEHOLDER = "change-me-to-a-random-secret"
MIN_ADMIN_TOKEN_LENGTH = 16


class Settings(BaseSettings):
    """Typed gateway settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core services
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@postgres:5432/llm_gateway",
        repr=False,
    )
    db_connect_timeout_seconds: float = Field(default=5.0, gt=0.0)
    db_command_timeout_seconds: float = Field(default=10.0, gt=0.0)
    db_fail_backoff_seconds: float = Field(default=5.0, ge=0.0)
    redis_url: str = Field(default="redis://redis:6379/0", repr=False)
    redis_fail_backoff_seconds: float = Field(default=5.0, ge=0.0)
    admin_token: str = Field(default=DEFAULT_ADMIN_TOKEN_PLACEHOLDER, repr=False)

    @field_validator("admin_token")
    @classmethod
    def validate_admin_token(cls, value: str) -> str:
        """Reject empty or short ADMIN_TOKEN values at startup."""
        if not value or not value.strip() or len(value) < MIN_ADMIN_TOKEN_LENGTH:
            raise ValueError(
                f"ADMIN_TOKEN must not be empty and must be at least "
                f"{MIN_ADMIN_TOKEN_LENGTH} characters"
            )
        return value

    # Provider credentials & base URLs
    mock_base_url: str = "http://mock-llm:8001"
    mock_b_base_url: str = "http://mock-llm-b:8002"
    provider_openai_api_key: str | None = Field(default=None, repr=False)
    provider_openai_base_url: str = "https://api.openai.com/v1"
    provider_groq_api_key: str | None = Field(default=None, repr=False)
    provider_groq_base_url: str = "https://api.groq.com/openai/v1"

    # Logging, debug & request limits
    debug: bool = False
    log_prompts: bool = False
    log_level: str = "INFO"
    log_queue_maxsize: int = Field(default=10_000, ge=1)
    log_shutdown_timeout_seconds: float = Field(default=10.0, gt=0.0)
    metrics_public: bool = False
    max_request_body_bytes: int = Field(default=1_048_576, ge=1)
    default_max_tokens: int = Field(default=1024, ge=1)

    # Caching
    semantic_cache_enabled: bool = True
    semantic_cache_default_enabled: bool = False
    semantic_embedder_backend: Literal["sentence_transformers", "fake"] = "sentence_transformers"
    semantic_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_embedding_dim: int = Field(default=384, ge=1)
    semantic_max_input_tokens: int = Field(default=256, ge=1)
    semantic_max_entries: int = Field(default=10_000, ge=1)
    semantic_embed_concurrency: int = Field(default=4, ge=1)
    semantic_index_name: str = "idx:gw_sem_cache"
    semantic_key_prefix: str = "gw:cache:sem:"
    semantic_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=86400, ge=1)
    cache_max_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    cache_max_entries: int = Field(default=10_000, ge=1)
    cache_max_entry_bytes: int = Field(default=524_288, ge=1)
    cache_stream_chunk_delay_ms: float = Field(default=0.0, ge=0.0)
    cache_fallback_responses: bool = False

    # Timeouts, retries, fallbacks & retry budget (FR-6.1 / S17 / S18)
    upstream_connect_timeout_seconds: float = Field(default=3.0, gt=0.0)
    upstream_ttft_timeout_seconds: float = Field(default=15.0, gt=0.0)
    upstream_stream_idle_timeout_seconds: float = Field(default=30.0, gt=0.0)
    upstream_candidate_timeout_seconds: float = Field(default=25.0, gt=0.0)
    upstream_total_timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_total_attempts: int = Field(default=4, ge=1)
    upstream_max_retries: int = Field(default=2, ge=0)
    upstream_retry_base_delay_seconds: float = Field(default=0.25, ge=0.0)
    upstream_retry_max_delay_seconds: float = Field(default=5.0, gt=0.0)
    upstream_retry_after_max_seconds: float = Field(default=30.0, ge=0.0)
    upstream_retry_budget_ratio: float = Field(default=0.20, ge=0.0, le=1.0)
    upstream_retry_budget_window_seconds: float = Field(default=60.0, gt=0.0)
    upstream_retry_budget_min_allowance: int = Field(default=2, ge=0)

    # S19: Circuit breaker
    circuit_enabled: bool = True
    circuit_failure_threshold: int = Field(default=5, ge=1)
    circuit_error_rate_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    circuit_window_size: int = Field(default=20, ge=1)
    circuit_min_samples: int = Field(default=10, ge=1)
    circuit_open_seconds: float = Field(default=30.0, gt=0.0)
    circuit_probe_timeout_seconds: float = Field(default=10.0, gt=0.0)

    # Config paths
    models_config_path: Path = Path("config/models.yaml")
    pricing_config_path: Path = Path("config/pricing.yaml")
    routing_config_path: Path = Path("config/routing.yaml")


class ProviderConfig(BaseModel):
    """Per-provider capability flags configured in `models.yaml`."""

    supports_stream_usage: bool = False


_DEFAULT_PROVIDER_CAPS: dict[str, ProviderConfig] = {
    "mock": ProviderConfig(supports_stream_usage=True),
    "openai": ProviderConfig(supports_stream_usage=True),
}


class CandidateConfig(BaseModel):
    """Single upstream (provider, model) candidate for an alias."""

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    base_url: str | None = None


class AliasConfig(BaseModel):
    """Model alias definition: either an ordered candidate chain or a routed alias."""

    candidates: list[CandidateConfig] = Field(default_factory=list)
    router: str | None = None
    tiers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_target(self) -> "AliasConfig":
        """Ensure an alias defines either candidates or a router with tiers."""
        has_candidates = len(self.candidates) > 0
        has_router = bool(self.router) and len(self.tiers) > 0
        if not has_candidates and not has_router:
            raise ValueError(
                "Alias must define either non-empty 'candidates' or both 'router' and 'tiers'."
            )
        return self


class ModelsConfig(BaseModel):
    """Validated representation of `config/models.yaml`."""

    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    aliases: dict[str, AliasConfig] = Field(default_factory=dict)

    def get_alias(self, name: str) -> AliasConfig | None:
        """Return the configuration for a model alias, or None if unknown."""
        return self.aliases.get(name)

    def list_aliases(self) -> list[str]:
        """Return configured alias names in definition order."""
        return list(self.aliases.keys())

    def supports_stream_usage(self, provider_name: str) -> bool:
        """Return True if `provider_name` supports `stream_options.include_usage`."""
        cfg = self.providers.get(provider_name) or _DEFAULT_PROVIDER_CAPS.get(provider_name)
        return cfg.supports_stream_usage if cfg is not None else False


class ModelPricing(BaseModel):
    """Per-model token pricing entry loaded from `config/pricing.yaml`."""

    input_per_million_usd: Decimal = Field(ge=Decimal("0"))
    output_per_million_usd: Decimal = Field(ge=Decimal("0"))
    is_virtual: bool = False
    billing_label: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    effective_date: str = Field(min_length=1)
    verified: bool = False
    verified_on: str | None = None


_ONE_MILLION = Decimal("1000000")


class PricingConfig(BaseModel):
    """Validated representation of `config/pricing.yaml`."""

    models: dict[str, ModelPricing] = Field(default_factory=dict)

    def compute_cost_usd(
        self,
        model_name: str | None,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> Decimal:
        """Compute virtual or list USD cost for `(model_name, prompt_tokens, completion_tokens)`."""
        if not model_name:
            return Decimal("0")
        entry = self.models.get(model_name)
        if entry is None:
            return Decimal("0")
        prompt_cost = Decimal(max(0, prompt_tokens)) * entry.input_per_million_usd
        completion_cost = Decimal(max(0, completion_tokens)) * entry.output_per_million_usd
        return ((prompt_cost + completion_cost) / _ONE_MILLION).quantize(Decimal("0.0000000001"))


class RoutingThresholdsConfig(BaseModel):
    """Numeric thresholds evaluated by the rule-based router (`config/routing.yaml`)."""

    prompt_tokens_gt: int = Field(default=500, ge=0)
    turns_gt: int = Field(default=6, ge=0)


class CodeRuleConfig(BaseModel):
    """Code fences and keyword triggers loaded from `config/routing.yaml`."""

    fences: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class ReasoningRuleConfig(BaseModel):
    """Reasoning keyword triggers loaded from `config/routing.yaml`."""

    keywords: list[str] = Field(default_factory=list)


class RoutingConfig(BaseModel):
    """Validated representation of `config/routing.yaml`."""

    version: int = 1
    default_tier: str = Field(default="cheap", min_length=1)
    thresholds: RoutingThresholdsConfig = Field(default_factory=RoutingThresholdsConfig)
    code: CodeRuleConfig = Field(default_factory=CodeRuleConfig)
    reasoning: ReasoningRuleConfig = Field(default_factory=ReasoningRuleConfig)


def _load_yaml_mapping(path: Path | str, label: str) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"{label} configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping at root of {config_path}, got {type(raw).__name__}")
    return raw


def load_models_config(path: Path | str) -> ModelsConfig:
    """Load and validate model aliases and provider flags from a YAML file."""
    return ModelsConfig.model_validate(_load_yaml_mapping(path, "Models"))


def load_pricing_config(path: Path | str) -> PricingConfig:
    """Load and validate model token pricing from a YAML file."""
    return PricingConfig.model_validate(_load_yaml_mapping(path, "Pricing"))


def load_routing_config(path: Path | str) -> RoutingConfig:
    """Load and validate rule-based routing rules from a YAML file."""
    return RoutingConfig.model_validate(_load_yaml_mapping(path, "Routing"))
