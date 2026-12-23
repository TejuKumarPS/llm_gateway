"""Configuration for the mock LLM server."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MockSettings(BaseSettings):
    """Environment-driven settings for mock latency, error injection, and output size."""

    model_config = SettingsConfigDict(env_prefix="MOCK_", extra="ignore")

    latency_ms: float = Field(default=0.0, ge=0.0)
    hang_seconds: float = Field(default=0.0, ge=0.0)
    token_delay_ms: float = Field(default=0.0, ge=0.0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    error_sequence: str | None = None
    error_status_code: int = Field(default=500, ge=400, le=599)
    output_tokens: int = Field(default=32, ge=1)
