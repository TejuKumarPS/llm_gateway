"""ASGI middleware for X-Request-Id propagation and structured access logging."""

import re
import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger(__name__)

_REQUEST_ID_HEADER = b"x-request-id"
_MAX_REQUEST_ID_LEN = 64
_VALID_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _extract_request_id(headers: list[tuple[bytes, bytes]]) -> str:
    """Read `X-Request-Id` from request headers if valid, else generate a new UUIDv4."""
    for name, value in headers:
        if name.lower() == _REQUEST_ID_HEADER:
            candidate = value.decode("latin-1").strip(" \t")
            if (
                candidate
                and len(candidate) <= _MAX_REQUEST_ID_LEN
                and _VALID_REQUEST_ID_RE.fullmatch(candidate)
            ):
                return candidate
    return str(uuid.uuid4())


class RequestIDMiddleware:
    """Pure ASGI middleware that assigns X-Request-Id and logs request completion."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _extract_request_id(scope.get("headers", []))
        state = scope.setdefault("state", {})
        state["request_id"] = request_id

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter()
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = list(message.get("headers", []))
                if not any(k.lower() == _REQUEST_ID_HEADER for k, _ in headers):
                    headers.append((_REQUEST_ID_HEADER, request_id.encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
            logger.info(
                "http_request",
                method=scope.get("method", ""),
                path=scope.get("path", ""),
                status_code=status_code,
                duration_ms=duration_ms,
            )
            structlog.contextvars.clear_contextvars()
