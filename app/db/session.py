"""Async SQLAlchemy engine and session factory helpers."""

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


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


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an async database session."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        yield session
