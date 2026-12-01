"""OpenAI-compatible error types and FastAPI exception handlers."""

from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = structlog.get_logger(__name__)

_HTTP_STATUS_TYPE_MAP: dict[int, tuple[str, str]] = {
    400: ("invalid_request_error", "bad_request"),
    401: ("authentication_error", "invalid_api_key"),
    403: ("permission_error", "key_disabled"),
    404: ("invalid_request_error", "not_found"),
    405: ("invalid_request_error", "method_not_allowed"),
    413: ("invalid_request_error", "request_too_large"),
    429: ("rate_limit_error", "rate_limit_exceeded"),
    502: ("upstream_error", "bad_gateway"),
    503: ("service_unavailable_error", "circuit_open"),
    504: ("timeout_error", "gateway_timeout"),
}


class GatewayError(Exception):
    """Base exception rendered as an OpenAI-style error JSON response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "server_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param
        self.headers = headers

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the standard OpenAI error envelope."""
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.code,
                "param": self.param,
            }
        }


class BadRequestError(GatewayError):
    """400 Invalid Request."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_request",
        param: str | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=400,
            error_type="invalid_request_error",
            code=code,
            param=param,
        )


class AuthenticationError(GatewayError):
    """401 Missing or invalid API key."""

    def __init__(
        self,
        message: str = "Invalid or missing API key",
        *,
        code: str = "invalid_api_key",
    ) -> None:
        super().__init__(
            message,
            status_code=401,
            error_type="authentication_error",
            code=code,
        )


class PermissionDeniedError(GatewayError):
    """403 API key disabled or forbidden."""

    def __init__(
        self,
        message: str = "API key is disabled",
        *,
        code: str = "key_disabled",
    ) -> None:
        super().__init__(
            message,
            status_code=403,
            error_type="permission_error",
            code=code,
        )


class PayloadTooLargeError(GatewayError):
    """413 Request body exceeds maximum allowed size."""

    def __init__(
        self,
        message: str = "Request body too large",
        *,
        code: str = "request_too_large",
    ) -> None:
        super().__init__(
            message,
            status_code=413,
            error_type="invalid_request_error",
            code=code,
        )


class RateLimitError(GatewayError):
    """429 Rate limit or daily budget exceeded."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        *,
        code: str = "rate_limit_exceeded",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=429,
            error_type="rate_limit_error",
            code=code,
            headers=headers,
        )


class UpstreamError(GatewayError):
    """502 All upstream providers failed."""

    def __init__(
        self,
        message: str = "All upstream providers failed",
        *,
        code: str = "upstream_error",
    ) -> None:
        super().__init__(
            message,
            status_code=502,
            error_type="upstream_error",
            code=code,
        )


class ServiceUnavailableError(GatewayError):
    """503 All circuits open or service unavailable."""

    def __init__(
        self,
        message: str = "Service temporarily unavailable",
        *,
        code: str = "circuit_open",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_type="service_unavailable_error",
            code=code,
            headers=headers,
        )


class GatewayTimeoutError(GatewayError):
    """504 Total request timeout reached."""

    def __init__(
        self,
        message: str = "Upstream request timed out",
        *,
        code: str = "gateway_timeout",
    ) -> None:
        super().__init__(
            message,
            status_code=504,
            error_type="timeout_error",
            code=code,
        )


def _error_response(
    status_code: int,
    message: str,
    error_type: str,
    code: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "code": code,
                "param": param,
            }
        },
        headers=headers,
    )


def register_error_handlers(app: FastAPI) -> None:
    """Attach OpenAI-compatible exception handlers to a FastAPI app."""

    @app.exception_handler(GatewayError)
    async def handle_gateway_error(_request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        param: str | None = None
        message = "Invalid request body"
        if errors:
            first = errors[0]
            loc = [str(part) for part in first.get("loc", ()) if part != "body"]
            param = ".".join(loc) if loc else None
            msg = first.get("msg", "Invalid value")
            message = f"{param}: {msg}" if param else str(msg)
        return _error_response(
            status_code=400,
            message=message,
            error_type="invalid_request_error",
            code="invalid_request",
            param=param,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        error_type, default_code = _HTTP_STATUS_TYPE_MAP.get(
            exc.status_code, ("server_error", "http_error")
        )
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        headers = dict(exc.headers) if exc.headers else None
        return _error_response(
            status_code=exc.status_code,
            message=detail,
            error_type=error_type,
            code=default_code,
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.exception("unhandled_exception", request_id=request_id, exc_info=exc)
        headers = {"X-Request-Id": request_id} if request_id else None
        return _error_response(
            status_code=500,
            message="Internal server error",
            error_type="server_error",
            code="internal_error",
            headers=headers,
        )
