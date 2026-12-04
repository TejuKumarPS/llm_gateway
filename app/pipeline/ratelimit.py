"""Per-key requests-per-minute (RPM) token bucket rate limiter backed by Redis Lua."""

import math
import uuid
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.auth import AuthenticatedKey
from app.core.redis_backoff import RedisBackoff

logger = structlog.get_logger(__name__)

RPM_WINDOW_MS = 60_000
RPM_BUCKET_TTL_SECONDS = 120

# Single atomic Lua script using Redis server TIME so all gateway replicas agree.
# KEYS[1]: gw:rl:{key_id}:rpm
# ARGV[1]: capacity (requests per minute)
# ARGV[2]: cost (requests consumed, 1 for RPM)
# ARGV[3]: window_ms (60000)
# ARGV[4]: ttl_seconds (120)
# Returns: {allowed (0|1), remaining_floor, retry_after_ms, reset_epoch_seconds}
RPM_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local cost = tonumber(ARGV[2])
local window_ms = tonumber(ARGV[3])
local ttl_seconds = tonumber(ARGV[4])

local time_reply = redis.call("TIME")
local now_ms = tonumber(time_reply[1]) * 1000 + math.floor(tonumber(time_reply[2]) / 1000)
local rate_per_ms = capacity / window_ms

local state = redis.call("HMGET", key, "tokens", "last_ms")
local tokens = tonumber(state[1])
local last_ms = tonumber(state[2])

if tokens == nil or last_ms == nil then
    tokens = capacity
    last_ms = now_ms
else
    local elapsed_ms = now_ms - last_ms
    if elapsed_ms > 0 then
        tokens = math.min(capacity, tokens + elapsed_ms * rate_per_ms)
    end
    last_ms = now_ms
end

local allowed = 0
local retry_after_ms = 0
if tokens >= cost then
    allowed = 1
    tokens = tokens - cost
else
    local deficit = cost - tokens
    retry_after_ms = math.ceil(deficit / rate_per_ms)
end

local reset_after_ms = math.ceil((capacity - tokens) / rate_per_ms)
if reset_after_ms < 0 then
    reset_after_ms = 0
end
local reset_epoch = math.ceil((now_ms + reset_after_ms) / 1000)
local remaining = math.floor(tokens)
if remaining < 0 then
    remaining = 0
end

redis.call("HSET", key, "tokens", tostring(tokens), "last_ms", tostring(last_ms))
redis.call("EXPIRE", key, ttl_seconds)

return {allowed, remaining, retry_after_ms, reset_epoch}
"""


def rpm_bucket_key(key_id: uuid.UUID | str) -> str:
    """Return the Redis key storing the RPM token bucket for an API key."""
    return f"gw:rl:{key_id}:rpm"


class FailOpenCounter:
    """In-process metric-ready counter incremented whenever rate limiting fails open."""

    def __init__(self) -> None:
        self._value = 0

    @property
    def value(self) -> int:
        """Current count of fail-open events."""
        return self._value

    def inc(self, amount: int = 1) -> int:
        """Increment counter by `amount` and return the updated value."""
        self._value += amount
        return self._value

    def reset(self) -> None:
        """Reset counter to zero (primarily for unit tests)."""
        self._value = 0


rate_limit_fail_open_counter = FailOpenCounter()


@dataclass(slots=True, frozen=True)
class RateLimitResult:
    """Outcome of a single rate-limit admission check."""

    allowed: bool
    limit: int
    remaining: int
    reset_epoch: int
    retry_after_seconds: int = 0
    unlimited: bool = False
    fail_open: bool = False

    def headers(self, *, include_retry_after: bool = False) -> dict[str, str]:
        """Build `X-RateLimit-*` (and optional `Retry-After`) response headers."""
        if self.unlimited or self.fail_open:
            return {}
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Remaining-Requests": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_epoch),
        }
        if include_retry_after and not self.allowed:
            headers["Retry-After"] = str(max(1, self.retry_after_seconds))
        return headers


class RPMRateLimiter:
    """Atomic per-key RPM rate limiter using a Redis Lua token bucket."""

    def __init__(
        self,
        fail_open_counter: FailOpenCounter | None = None,
        backoff: RedisBackoff | None = None,
    ) -> None:
        self.fail_open_counter = fail_open_counter or rate_limit_fail_open_counter
        self.backoff = backoff or RedisBackoff()
        self._scripts: WeakKeyDictionary[Any, Any] = WeakKeyDictionary()

    def _get_script(self, redis_client: Redis) -> Any | None:
        register = getattr(redis_client, "register_script", None)
        if not callable(register):
            return None
        try:
            script = self._scripts.get(redis_client)
        except TypeError:
            return register(RPM_TOKEN_BUCKET_LUA)
        if script is None:
            script = register(RPM_TOKEN_BUCKET_LUA)
            self._scripts[redis_client] = script
        return script

    async def check_rpm(
        self,
        redis_client: Redis | None,
        api_key: AuthenticatedKey,
        *,
        cost: int = 1,
    ) -> RateLimitResult:
        """Check and deduct `cost` requests from `api_key`'s RPM token bucket.

        Keys with `rpm_limit == 0` (or `None`) are treated as unlimited.
        If Redis is unavailable, fails open (allows request, logs warning, increments counter)
        and skips Redis calls during the configured backoff window.
        """
        rpm_limit = api_key.rpm_limit
        if rpm_limit is None or rpm_limit <= 0:
            return RateLimitResult(
                allowed=True,
                limit=0,
                remaining=0,
                reset_epoch=0,
                unlimited=True,
            )

        if redis_client is None:
            self.fail_open_counter.inc()
            logger.warning(
                "rate_limit_redis_missing_fail_open",
                api_key_id=str(api_key.id),
            )
            return RateLimitResult(
                allowed=True,
                limit=rpm_limit,
                remaining=rpm_limit,
                reset_epoch=0,
                fail_open=True,
            )

        if self.backoff.should_skip():
            self.fail_open_counter.inc()
            return RateLimitResult(
                allowed=True,
                limit=rpm_limit,
                remaining=rpm_limit,
                reset_epoch=0,
                fail_open=True,
            )

        bucket_key = rpm_bucket_key(api_key.id)
        args = [rpm_limit, cost, RPM_WINDOW_MS, RPM_BUCKET_TTL_SECONDS]

        try:
            script = self._get_script(redis_client)
            if script is not None:
                raw_reply = await script(keys=[bucket_key], args=args)
            else:
                raw_reply = await redis_client.eval(  # type: ignore[misc]
                    RPM_TOKEN_BUCKET_LUA, 1, bucket_key, *args
                )
        except (RedisError, OSError) as exc:
            self.backoff.record_failure()
            self.fail_open_counter.inc()
            logger.warning(
                "rate_limit_redis_unavailable_fail_open",
                api_key_id=str(api_key.id),
                error=str(exc),
            )
            return RateLimitResult(
                allowed=True,
                limit=rpm_limit,
                remaining=rpm_limit,
                reset_epoch=0,
                fail_open=True,
            )

        self.backoff.record_success()

        allowed = bool(int(raw_reply[0]))
        remaining = max(0, int(raw_reply[1]))
        retry_after_ms = max(0, int(raw_reply[2]))
        reset_epoch = max(0, int(raw_reply[3]))
        retry_after_seconds = math.ceil(retry_after_ms / 1000.0) if not allowed else 0
        if not allowed and retry_after_seconds < 1:
            retry_after_seconds = 1

        return RateLimitResult(
            allowed=allowed,
            limit=rpm_limit,
            remaining=remaining,
            reset_epoch=reset_epoch,
            retry_after_seconds=retry_after_seconds,
        )
