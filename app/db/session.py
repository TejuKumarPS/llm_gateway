"""Async SQLAlchemy engine, session factory, and 503 unavailability helpers."""

import asyncio
import contextlib
import math
from collections.abc import AsyncIterator
from typing import Any, NoReturn

import structlog
from asyncpg import exceptions as asyncpg_exceptions
from fastapi import Request
from sqlalchemy.engine import make_url
from sqlalchemy.exc import (
    DBAPIError,
    DisconnectionError,
    InterfaceError,
    InvalidatePoolError,
    OperationalError,
)
from sqlalchemy.exc import TimeoutError as SQLAlchemyTimeoutError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.errors import GatewayError, ServiceUnavailableError

logger = structlog.get_logger(__name__)

_TRANSIENT_SA_ERRORS = (
    OperationalError,
    InterfaceError,
    DisconnectionError,
    InvalidatePoolError,
    SQLAlchemyTimeoutError,
)
_TRANSIENT_APG_ERRORS = (
    asyncpg_exceptions.PostgresConnectionError,
    asyncpg_exceptions.InterfaceError,
    asyncpg_exceptions.OperatorInterventionError,
    asyncpg_exceptions.PostgresIOError,
    asyncpg_exceptions.TooManyConnectionsError,
    asyncpg_exceptions.IdleInTransactionSessionTimeoutError,
    asyncpg_exceptions.TransactionTimeoutError,
)


def classify_db_error_reason(exc: BaseException) -> str:
    """Classify a database connectivity or timeout failure into a bounded metric label."""
    cls_name = type(exc).__name__
    if (
        isinstance(
            exc,
            (
                TimeoutError,
                SQLAlchemyTimeoutError,
                asyncpg_exceptions.QueryCanceledError,
                asyncpg_exceptions.IdleSessionTimeoutError,
                asyncpg_exceptions.IdleInTransactionSessionTimeoutError,
                asyncpg_exceptions.TransactionTimeoutError,
            ),
        )
        or "Timeout" in cls_name
    ):
        return "timeout"
    if (
        isinstance(
            exc,
            (
                OSError,
                OperationalError,
                InterfaceError,
                DisconnectionError,
                InvalidatePoolError,
                asyncpg_exceptions.PostgresConnectionError,
                asyncpg_exceptions.InterfaceError,
                asyncpg_exceptions.OperatorInterventionError,
                asyncpg_exceptions.PostgresIOError,
                asyncpg_exceptions.TooManyConnectionsError,
            ),
        )
        or "Connection" in cls_name
        or "CannotConnect" in cls_name
    ):
        return "connect_error"
    if isinstance(exc, DBAPIError) and getattr(exc, "orig", None) is not None:
        return classify_db_error_reason(exc.orig)
    return "unavailable"


def is_db_transient_error(exc: BaseException) -> bool:
    """Return True only for SQLAlchemy/asyncpg connection, timeout, operational, or OS errors."""
    if isinstance(exc, GatewayError):
        return False
    if isinstance(exc, (TimeoutError, OSError, *_TRANSIENT_SA_ERRORS, *_TRANSIENT_APG_ERRORS)):
        return True
    if isinstance(exc, DBAPIError):
        if getattr(exc, "connection_invalidated", False):
            return True
        orig = getattr(exc, "orig", None)
        if orig is not None and isinstance(orig, (TimeoutError, OSError, *_TRANSIENT_APG_ERRORS)):
            return True
    return False


def raise_db_unavailable(
    exc: BaseException | None,
    *,
    component: str,
    metrics: Any = None,
    retry_after_seconds: int = 5,
    reason_override: str | None = None,
) -> NoReturn:
    """Log one concise warning, bump bounded DB error metrics, and raise 503."""
    reason = reason_override or (
        classify_db_error_reason(exc) if exc is not None else "unavailable"
    )
    if metrics is not None:
        metrics.record_db_error(component=component, reason=reason)
    logger.warning(
        "postgres_unavailable",
        component=component,
        reason=reason,
        error_type=type(exc).__name__ if exc is not None else "None",
    )
    raise ServiceUnavailableError(
        "Database temporarily unavailable",
        code="service_unavailable",
        headers={"Retry-After": str(max(1, retry_after_seconds))},
    )


class _BoundedTimeoutSession:
    """Wraps a session's async DB operations with per-command timeouts."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        command_timeout_seconds: float,
    ) -> None:
        self._session = session
        self._command_timeout_seconds = max(0.001, command_timeout_seconds)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.wait_for(
            self._session.execute(*args, **kwargs),
            timeout=self._command_timeout_seconds,
        )

    async def commit(self) -> None:
        await asyncio.wait_for(
            self._session.commit(),
            timeout=self._command_timeout_seconds,
        )

    async def refresh(self, *args: Any, **kwargs: Any) -> None:
        await asyncio.wait_for(
            self._session.refresh(*args, **kwargs),
            timeout=self._command_timeout_seconds,
        )

    async def flush(self, *args: Any, **kwargs: Any) -> None:
        await asyncio.wait_for(
            self._session.flush(*args, **kwargs),
            timeout=self._command_timeout_seconds,
        )

    async def rollback(self) -> None:
        await asyncio.wait_for(
            self._session.rollback(),
            timeout=self._command_timeout_seconds,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def create_db_engine_and_sessionmaker(
    database_url: str,
    *,
    connect_timeout_seconds: float = 5.0,
    command_timeout_seconds: float = 10.0,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an async SQLAlchemy engine and session factory."""
    url = make_url(database_url)
    connect_args: dict[str, object] = {}
    if "asyncpg" in url.drivername:
        connect_args = {
            "timeout": connect_timeout_seconds,
            "command_timeout": command_timeout_seconds,
        }
    engine = create_async_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    return engine, session_factory


async def get_db_session(request: Request) -> AsyncIterator[Any]:
    """FastAPI dependency yielding an async DB session with bounded timeouts and 503 mapping."""
    settings = getattr(request.app.state, "settings", None)
    metrics = getattr(request.app.state, "metrics", None)
    connect_timeout = float(getattr(settings, "db_connect_timeout_seconds", 5.0))
    command_timeout = float(getattr(settings, "db_command_timeout_seconds", 10.0))
    retry_after = max(1, math.ceil(connect_timeout))

    session_factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "session_factory", None
    )
    if session_factory is None:
        raise_db_unavailable(
            None, component="admin", metrics=metrics, retry_after_seconds=retry_after
        )

    cm = None
    session: AsyncSession | None = None
    try:
        cm = session_factory()
        session = await asyncio.wait_for(cm.__aenter__(), timeout=max(0.001, connect_timeout))
    except Exception as exc:
        if cm is not None:
            with contextlib.suppress(Exception):
                await cm.__aexit__(type(exc), exc, exc.__traceback__)
        if is_db_transient_error(exc):
            raise_db_unavailable(
                exc, component="admin", metrics=metrics, retry_after_seconds=retry_after
            )
        raise

    proxy = _BoundedTimeoutSession(session, command_timeout_seconds=command_timeout)
    db_failed = False
    try:
        yield proxy
    except GatewayError:
        raise
    except Exception as exc:
        if is_db_transient_error(exc):
            db_failed = True
            raise_db_unavailable(
                exc, component="admin", metrics=metrics, retry_after_seconds=retry_after
            )
        raise
    finally:
        close_timeout = min(0.1, connect_timeout) if db_failed else max(0.001, connect_timeout)
        try:
            await asyncio.wait_for(cm.__aexit__(None, None, None), timeout=close_timeout)
        except Exception as exc:
            logger.warning(
                "postgres_session_close_failed",
                component="admin",
                error_type=type(exc).__name__,
            )
