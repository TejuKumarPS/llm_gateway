"""Unit tests for core settings, models.yaml loader, error handlers, middleware, and logging."""

import io
import json
import logging
import uuid
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from app.core.config import (
    DEFAULT_ADMIN_TOKEN_PLACEHOLDER,
    Settings,
    load_models_config,
)
from app.core.errors import (
    AuthenticationError,
    BadRequestError,
    GatewayTimeoutError,
    PayloadTooLargeError,
    PermissionDeniedError,
    RateLimitError,
    ServiceUnavailableError,
    UpstreamError,
)
from app.core.logging import configure_logging, get_logger
from app.main import create_app


def test_settings_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.log_prompts is False
    assert defaults.semantic_threshold == 0.92
    assert defaults.cache_ttl_seconds == 86400
    assert defaults.cache_max_temperature == 0.3
    assert defaults.max_request_body_bytes == 1_048_576

    monkeypatch.setenv("LOG_PROMPTS", "true")
    monkeypatch.setenv("SEMANTIC_THRESHOLD", "0.95")
    monkeypatch.setenv("ADMIN_TOKEN", "super-secret-token")
    monkeypatch.setenv("PROVIDER_OPENAI_API_KEY", "sk-secret-key")

    overridden = Settings(_env_file=None)
    assert overridden.log_prompts is True
    assert overridden.semantic_threshold == 0.95
    assert overridden.admin_token == "super-secret-token"
    assert overridden.provider_openai_api_key == "sk-secret-key"
    assert "super-secret-token" not in repr(overridden)
    assert "sk-secret-key" not in repr(overridden)


def test_load_models_config_default_file() -> None:
    cfg = load_models_config(Path("config/models.yaml"))
    assert cfg.list_aliases() == ["fast", "strong", "auto"]
    fast = cfg.get_alias("fast")
    assert fast is not None
    assert fast.candidates[0].provider == "mock"
    assert fast.candidates[0].model == "mock-small"

    auto = cfg.get_alias("auto")
    assert auto is not None
    assert auto.router == "rules"
    assert auto.tiers == {"cheap": "fast", "strong": "strong"}


def test_load_models_config_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_models_config(tmp_path / "missing.yaml")

    invalid_file = tmp_path / "bad.yaml"
    invalid_file.write_text("aliases:\n  broken: {}\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_models_config(invalid_file)


def _build_test_app() -> TestClient:
    app = create_app(Settings(_env_file=None))

    class _Item(BaseModel):
        count: int

    @app.get("/test/request-id")
    async def get_req_id(request: Request) -> dict[str, str]:
        return {"request_id": request.state.request_id}

    @app.post("/test/validate")
    async def validate_body(item: _Item) -> dict[str, int]:
        return {"count": item.count}

    @app.get("/test/rate-limit")
    async def raise_rate_limit() -> None:
        raise RateLimitError(headers={"Retry-After": "12"})

    @app.get("/test/auth")
    async def raise_auth() -> None:
        raise AuthenticationError()

    @app.get("/test/disabled")
    async def raise_disabled() -> None:
        raise PermissionDeniedError()

    @app.get("/test/bad")
    async def raise_bad() -> None:
        raise BadRequestError("Invalid model", param="model")

    @app.get("/test/large")
    async def raise_large() -> None:
        raise PayloadTooLargeError()

    @app.get("/test/upstream")
    async def raise_upstream() -> None:
        raise UpstreamError()

    @app.get("/test/circuit")
    async def raise_circuit() -> None:
        raise ServiceUnavailableError(headers={"Retry-After": "30"})

    @app.get("/test/timeout")
    async def raise_timeout() -> None:
        raise GatewayTimeoutError()

    @app.get("/test/crash")
    async def raise_crash() -> None:
        raise RuntimeError("boom secret detail")

    return TestClient(app, raise_server_exceptions=False)


def test_request_id_middleware_assigns_and_preserves() -> None:
    client = _build_test_app()

    generated = client.get("/test/request-id")
    assert generated.status_code == 200
    header_id = generated.headers.get("X-Request-Id")
    assert header_id is not None
    uuid.UUID(header_id)  # valid UUIDv4
    assert generated.json()["request_id"] == header_id

    echoed = client.get("/test/request-id", headers={"X-Request-Id": "custom-req_42.a"})
    assert echoed.status_code == 200
    assert echoed.headers.get("X-Request-Id") == "custom-req_42.a"
    assert echoed.json()["request_id"] == "custom-req_42.a"


def test_request_id_middleware_replaces_overlong_and_invalid_ids() -> None:
    client = _build_test_app()

    exact_64 = "a" * 64
    resp_ok = client.get("/test/request-id", headers={"X-Request-Id": exact_64})
    assert resp_ok.status_code == 200
    assert resp_ok.headers.get("X-Request-Id") == exact_64
    assert resp_ok.json()["request_id"] == exact_64

    too_long = "a" * 65
    resp_long = client.get("/test/request-id", headers={"X-Request-Id": too_long})
    assert resp_long.status_code == 200
    long_id = resp_long.headers.get("X-Request-Id")
    assert long_id is not None
    assert long_id != too_long
    uuid.UUID(long_id)
    assert resp_long.json()["request_id"] == long_id

    for bad_id in ("bad id with spaces", "bad/slash", "bad;inject=1"):
        resp_bad = client.get("/test/request-id", headers={"X-Request-Id": bad_id})
        assert resp_bad.status_code == 200
        replaced_id = resp_bad.headers.get("X-Request-Id")
        assert replaced_id is not None
        assert replaced_id != bad_id
        uuid.UUID(replaced_id)
        assert resp_bad.json()["request_id"] == replaced_id


@pytest.mark.parametrize(
    ("path", "expected_status", "expected_type", "expected_code"),
    [
        ("/test/bad", 400, "invalid_request_error", "invalid_request"),
        ("/test/auth", 401, "authentication_error", "invalid_api_key"),
        ("/test/disabled", 403, "permission_error", "key_disabled"),
        ("/test/large", 413, "invalid_request_error", "request_too_large"),
        ("/test/rate-limit", 429, "rate_limit_error", "rate_limit_exceeded"),
        ("/test/upstream", 502, "upstream_error", "upstream_error"),
        ("/test/circuit", 503, "service_unavailable_error", "circuit_open"),
        ("/test/timeout", 504, "timeout_error", "gateway_timeout"),
    ],
)
def test_gateway_errors_render_openai_envelope(
    path: str, expected_status: int, expected_type: str, expected_code: str
) -> None:
    client = _build_test_app()
    resp = client.get(path, headers={"X-Request-Id": "err-trace-1"})
    assert resp.status_code == expected_status
    assert resp.headers.get("X-Request-Id") == "err-trace-1"
    error = resp.json()["error"]
    assert error["type"] == expected_type
    assert error["code"] == expected_code
    assert isinstance(error["message"], str) and error["message"]


def test_validation_http_and_unhandled_error_handlers() -> None:
    client = _build_test_app()

    val_resp = client.post("/test/validate", json={"count": "not-an-int"})
    assert val_resp.status_code == 400
    assert val_resp.json()["error"]["type"] == "invalid_request_error"
    assert val_resp.json()["error"]["param"] == "count"

    not_found = client.get("/does-not-exist")
    assert not_found.status_code == 404
    assert not_found.json()["error"]["code"] == "not_found"

    crash = client.get("/test/crash", headers={"X-Request-Id": "crash-req-9"})
    assert crash.status_code == 500
    assert crash.headers.get("X-Request-Id") == "crash-req-9"
    assert crash.json()["error"] == {
        "message": "Internal server error",
        "type": "server_error",
        "code": "internal_error",
        "param": None,
    }


def test_rate_limit_retry_after_header() -> None:
    client = _build_test_app()
    resp = client.get("/test/rate-limit")
    assert resp.status_code == 429
    assert resp.headers.get("Retry-After") == "12"


def test_structlog_emits_json_with_request_id() -> None:
    stream = io.StringIO()
    configure_logging("INFO")
    root = logging.getLogger()
    formatter = root.handlers[0].formatter
    root.handlers[0].setStream(stream)
    assert formatter is not None

    app = create_app(Settings(_env_file=None))
    # Re-attach stream handler because create_app calls configure_logging
    root = logging.getLogger()
    root.handlers[0].setStream(stream)

    @app.get("/test/log")
    async def log_something() -> dict[str, str]:
        get_logger("test").info("custom_event", detail="ok")
        return {"ok": "true"}

    client = TestClient(app)
    resp = client.get("/test/log", headers={"X-Request-Id": "log-trace-77"})
    assert resp.status_code == 200

    lines = [json.loads(line) for line in stream.getvalue().strip().splitlines() if line.strip()]
    assert len(lines) >= 2
    assert any(
        entry.get("event") == "custom_event" and entry.get("request_id") == "log-trace-77"
        for entry in lines
    )
    assert any(
        entry.get("event") == "http_request"
        and entry.get("request_id") == "log-trace-77"
        and entry.get("status_code") == 200
        for entry in lines
    )


@pytest.mark.parametrize("bad_token", ["", "   ", "too-short-15chr"])
def test_admin_token_rejects_empty_or_short(
    bad_token: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, admin_token=bad_token)

    monkeypatch.setenv("ADMIN_TOKEN", bad_token)
    with pytest.raises(ValidationError):
        create_app()


def test_admin_token_placeholder_logs_warning(capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Placeholder triggers warning at startup
    create_app(Settings(_env_file=None, admin_token=DEFAULT_ADMIN_TOKEN_PLACEHOLDER))
    out_placeholder = capsys.readouterr().out
    warn_lines = [
        json.loads(line) for line in out_placeholder.splitlines() if line.strip()
    ]
    assert any(
        entry.get("event") == "insecure_admin_token_placeholder"
        and entry.get("level") == "warning"
        for entry in warn_lines
    )

    # 2. Strong >=16-char non-placeholder token emits no placeholder warning
    create_app(Settings(_env_file=None, admin_token="strong-secret-token-16"))
    out_strong = capsys.readouterr().out
    strong_lines = [json.loads(line) for line in out_strong.splitlines() if line.strip()]
    assert not any(
        entry.get("event") == "insecure_admin_token_placeholder"
        for entry in strong_lines
    )
