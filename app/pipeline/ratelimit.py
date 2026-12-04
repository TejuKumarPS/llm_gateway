"""Per-key RPM and TPM token bucket rate limiters backed by Redis Lua scripts."""

import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.auth import AuthenticatedKey
from app.core.redis_backoff import RedisBackoff

logger = structlog.get_logger(__name__)

RATE_LIMIT_WINDOW_MS = 60_000
RATE_LIMIT_BUCKET_TTL_SECONDS = 120
# Keep S10 constant aliases for backwards compatibility with existing imports/tests.
RPM_WINDOW_MS = RATE_LIMIT_WINDOW_MS
RPM_BUCKET_TTL_SECONDS = RATE_LIMIT_BUCKET_TTL_SECONDS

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

# Atomic combined RPM + TPM admission script.
# Neither bucket is deducted unless both buckets allow the request, preventing
# a half-consumed state if RPM succeeds and TPM rejects (or vice versa).
# KEYS[1]: gw:rl:{key_id}:rpm
# KEYS[2]: gw:rl:{key_id}:tpm
# ARGV[1]: rpm_capacity (<= 0 disables RPM)
# ARGV[2]: rpm_cost (1)
# ARGV[3]: tpm_capacity (<= 0 disables TPM)
# ARGV[4]: tpm_cost (estimated input + max_tokens)
# ARGV[5]: window_ms (60000)
# ARGV[6]: ttl_seconds (120)
# Returns: {
#   allowed (0|1),
#   rpm_remaining, rpm_retry_ms, rpm_reset_epoch,
#   tpm_remaining, tpm_retry_ms, tpm_reset_epoch,
#   rejected_by (0=none, 1=rpm, 2=tpm, 3=both)
# }
ADMIT_RPM_TPM_LUA = """
local rpm_key = KEYS[1]
local tpm_key = KEYS[2]
local rpm_cap = tonumber(ARGV[1])
local rpm_cost = tonumber(ARGV[2])
local tpm_cap = tonumber(ARGV[3])
local tpm_cost = tonumber(ARGV[4])
local window_ms = tonumber(ARGV[5])
local ttl_seconds = tonumber(ARGV[6])

local time_reply = redis.call("TIME")
local now_ms = tonumber(time_reply[1]) * 1000 + math.floor(tonumber(time_reply[2]) / 1000)

local function load_bucket(key, cap)
    if cap <= 0 then
        return 0, now_ms, 0
    end
    local rate = cap / window_ms
    local state = redis.call("HMGET", key, "tokens", "last_ms")
    local tokens = tonumber(state[1])
    local last_ms = tonumber(state[2])
    if tokens == nil or last_ms == nil then
        tokens = cap
    else
        local elapsed_ms = now_ms - last_ms
        if elapsed_ms > 0 then
            tokens = math.min(cap, tokens + elapsed_ms * rate)
        end
    end
    return tokens, now_ms, rate
end

local rpm_tokens, _, rpm_rate = load_bucket(rpm_key, rpm_cap)
local tpm_tokens, _, tpm_rate = load_bucket(tpm_key, tpm_cap)

local rpm_ok = (rpm_cap <= 0) or (rpm_cost <= 0) or (rpm_tokens >= rpm_cost)
local tpm_ok = (tpm_cap <= 0) or (tpm_cost <= 0) or (tpm_tokens >= tpm_cost)

local allowed = 0
local rejected_by = 0
local rpm_retry_ms = 0
local tpm_retry_ms = 0

if rpm_ok and tpm_ok then
    allowed = 1
    if rpm_cap > 0 and rpm_cost > 0 then
        rpm_tokens = rpm_tokens - rpm_cost
        redis.call("HSET", rpm_key, "tokens", tostring(rpm_tokens), "last_ms", tostring(now_ms))
        redis.call("EXPIRE", rpm_key, ttl_seconds)
    end
    if tpm_cap > 0 and tpm_cost > 0 then
        tpm_tokens = tpm_tokens - tpm_cost
        redis.call("HSET", tpm_key, "tokens", tostring(tpm_tokens), "last_ms", tostring(now_ms))
        redis.call("EXPIRE", tpm_key, ttl_seconds)
    end
else
    if not rpm_ok and not tpm_ok then
        rejected_by = 3
    elseif not rpm_ok then
        rejected_by = 1
    else
        rejected_by = 2
    end
    if not rpm_ok then
        rpm_retry_ms = math.ceil((rpm_cost - rpm_tokens) / rpm_rate)
    end
    if not tpm_ok then
        tpm_retry_ms = math.ceil((tpm_cost - tpm_tokens) / tpm_rate)
    end
end

local function bucket_meta(cap, tokens, rate)
    if cap <= 0 then
        return 0, 0
    end
    local reset_ms = math.ceil((cap - tokens) / rate)
    if reset_ms < 0 then
        reset_ms = 0
    end
    local reset_epoch = math.ceil((now_ms + reset_ms) / 1000)
    local remaining = math.floor(tokens)
    if remaining < 0 then
        remaining = 0
    end
    return remaining, reset_epoch
end

local rpm_remaining, rpm_reset = bucket_meta(rpm_cap, rpm_tokens, rpm_rate)
local tpm_remaining, tpm_reset = bucket_meta(tpm_cap, tpm_tokens, tpm_rate)

return {
    allowed,
    rpm_remaining,
    rpm_retry_ms,
    rpm_reset,
    tpm_remaining,
    tpm_retry_ms,
    tpm_reset,
    rejected_by,
}
"""

# Atomic TPM refund / reconciliation Lua script.
# KEYS[1]: gw:rl:{key_id}:tpm
# ARGV[1]: tpm_capacity
# ARGV[2]: delta (reserved_tokens - actual_tokens; positive refunds, negative debits)
# ARGV[3]: window_ms (60000)
# ARGV[4]: ttl_seconds (120)
# Returns: {remaining_floor, reset_epoch_seconds}
TPM_REFUND_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local delta = tonumber(ARGV[2])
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
else
    local elapsed_ms = now_ms - last_ms
    if elapsed_ms > 0 then
        tokens = math.min(capacity, tokens + elapsed_ms * rate_per_ms)
    end
end

tokens = math.min(capacity, math.max(0, tokens + delta))

local reset_after_ms = math.ceil((capacity - tokens) / rate_per_ms)
if reset_after_ms < 0 then
    reset_after_ms = 0
end
local reset_epoch = math.ceil((now_ms + reset_after_ms) / 1000)
local remaining = math.floor(tokens)
if remaining < 0 then
    remaining = 0
end

redis.call("HSET", key, "tokens", tostring(tokens), "last_ms", tostring(now_ms))
redis.call("EXPIRE", key, ttl_seconds)

return {remaining, reset_epoch}
"""


def rpm_bucket_key(key_id: uuid.UUID | str) -> str:
    """Return the Redis key storing the RPM token bucket for an API key."""
    return f"gw:rl:{key_id}:rpm"


def tpm_bucket_key(key_id: uuid.UUID | str) -> str:
    """Return the Redis key storing the TPM token bucket for an API key."""
    return f"gw:rl:{key_id}:tpm"


class FailOpenCounter:
    """In-process metric-ready counter incremented whenever rate limiting fails open."""

    def __init__(self, on_inc: Callable[[int], None] | None = None) -> None:
        self._value = 0
        self._on_inc = on_inc

    @property
    def value(self) -> int:
        """Current count of fail-open events."""
        return self._value

    def inc(self, amount: int = 1) -> int:
        """Increment counter by `amount` and return the updated value."""
        self._value += amount
        if self._on_inc is not None:
            self._on_inc(amount)
        return self._value

    def reset(self) -> None:
        """Reset counter to zero (primarily for unit tests)."""
        self._value = 0


rate_limit_fail_open_counter = FailOpenCounter()


@dataclass(slots=True, frozen=True)
class RateLimitResult:
    """Outcome of a single rate-limit admission check (RPM and optional TPM)."""

    allowed: bool
    limit: int
    remaining: int
    reset_epoch: int
    retry_after_seconds: int = 0
    unlimited: bool = False
    fail_open: bool = False
    tpm_limit: int = 0
    tpm_remaining: int = 0
    tpm_reserved: int = 0
    tpm_unlimited: bool = True
    rejected_by: str | None = None

    def with_tpm_remaining(
        self, new_remaining: int, new_reset_epoch: int | None = None
    ) -> "RateLimitResult":
        """Return a copy with updated post-refund TPM remaining tokens."""
        reset_val = max(self.reset_epoch, new_reset_epoch or 0)
        return RateLimitResult(
            allowed=self.allowed,
            limit=self.limit,
            remaining=self.remaining,
            reset_epoch=reset_val,
            retry_after_seconds=self.retry_after_seconds,
            unlimited=self.unlimited,
            fail_open=self.fail_open,
            tpm_limit=self.tpm_limit,
            tpm_remaining=max(0, new_remaining),
            tpm_reserved=self.tpm_reserved,
            tpm_unlimited=self.tpm_unlimited,
            rejected_by=self.rejected_by,
        )

    def headers(self, *, include_retry_after: bool = False) -> dict[str, str]:
        """Build `X-RateLimit-*` (and optional `Retry-After`) response headers."""
        if self.fail_open or (self.unlimited and self.tpm_unlimited):
            return {}
        headers: dict[str, str] = {}
        if not self.unlimited and self.limit > 0:
            headers["X-RateLimit-Limit"] = str(self.limit)
            headers["X-RateLimit-Remaining"] = str(self.remaining)
            headers["X-RateLimit-Remaining-Requests"] = str(self.remaining)
        if not self.tpm_unlimited and self.tpm_limit > 0:
            headers["X-RateLimit-Limit-Tokens"] = str(self.tpm_limit)
            headers["X-RateLimit-Remaining-Tokens"] = str(self.tpm_remaining)
        if self.reset_epoch > 0:
            headers["X-RateLimit-Reset"] = str(self.reset_epoch)
        if include_retry_after and not self.allowed:
            headers["Retry-After"] = str(max(1, self.retry_after_seconds))
        return headers


class RPMRateLimiter:
    """Atomic per-key RPM and TPM rate limiter using Redis Lua token buckets."""

    def __init__(
        self,
        fail_open_counter: FailOpenCounter | None = None,
        backoff: RedisBackoff | None = None,
    ) -> None:
        self.fail_open_counter = fail_open_counter or rate_limit_fail_open_counter
        self.backoff = backoff or RedisBackoff()
        self._scripts: dict[str, WeakKeyDictionary[Any, Any]] = {
            "rpm": WeakKeyDictionary(),
            "admit": WeakKeyDictionary(),
            "refund": WeakKeyDictionary(),
        }

    def _get_script(self, redis_client: Redis, name: str, lua_source: str) -> Any | None:
        register = getattr(redis_client, "register_script", None)
        if not callable(register):
            return None
        cache = self._scripts[name]
        try:
            script = cache.get(redis_client)
        except TypeError:
            return register(lua_source)
        if script is None:
            script = register(lua_source)
            cache[redis_client] = script
        return script

    async def _run_lua(
        self,
        redis_client: Redis,
        name: str,
        lua_source: str,
        keys: list[str],
        args: list[int],
    ) -> Any:
        script = self._get_script(redis_client, name, lua_source)
        if script is not None:
            return await script(keys=keys, args=args)
        return await redis_client.eval(  # type: ignore[misc]
            lua_source, len(keys), *keys, *args
        )

    async def check_rpm(
        self,
        redis_client: Redis | None,
        api_key: AuthenticatedKey,
        *,
        cost: int = 1,
    ) -> RateLimitResult:
        """Check and deduct `cost` requests from `api_key`'s RPM token bucket."""
        rpm_limit = api_key.rpm_limit
        if rpm_limit is None or rpm_limit <= 0:
            return RateLimitResult(
                allowed=True,
                limit=0,
                remaining=0,
                reset_epoch=0,
                unlimited=True,
            )

        if redis_client is None or self.backoff.should_skip():
            self.fail_open_counter.inc()
            if redis_client is None:
                logger.warning("rate_limit_redis_missing_fail_open", api_key_id=str(api_key.id))
            return RateLimitResult(
                allowed=True,
                limit=rpm_limit,
                remaining=rpm_limit,
                reset_epoch=0,
                fail_open=True,
            )

        bucket_key = rpm_bucket_key(api_key.id)
        args = [rpm_limit, cost, RATE_LIMIT_WINDOW_MS, RATE_LIMIT_BUCKET_TTL_SECONDS]

        try:
            raw_reply = await self._run_lua(
                redis_client, "rpm", RPM_TOKEN_BUCKET_LUA, [bucket_key], args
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
            rejected_by="rpm" if not allowed else None,
        )

    async def check_admission(
        self,
        redis_client: Redis | None,
        api_key: AuthenticatedKey,
        *,
        reserved_tokens: int,
        rpm_cost: int = 1,
    ) -> RateLimitResult:
        """Atomically check both RPM and TPM buckets without leaving half-consumed state."""
        rpm_limit = api_key.rpm_limit if api_key.rpm_limit is not None else 0
        tpm_limit = api_key.tpm_limit if api_key.tpm_limit is not None else 0
        rpm_unlimited = rpm_limit <= 0
        tpm_unlimited = tpm_limit <= 0
        effective_tpm_cost = max(0, reserved_tokens) if not tpm_unlimited else 0

        if rpm_unlimited and tpm_unlimited:
            return RateLimitResult(
                allowed=True,
                limit=0,
                remaining=0,
                reset_epoch=0,
                unlimited=True,
                tpm_limit=0,
                tpm_remaining=0,
                tpm_reserved=0,
                tpm_unlimited=True,
            )

        if redis_client is None or self.backoff.should_skip():
            self.fail_open_counter.inc()
            if redis_client is None:
                logger.warning("rate_limit_redis_missing_fail_open", api_key_id=str(api_key.id))
            return RateLimitResult(
                allowed=True,
                limit=max(0, rpm_limit),
                remaining=max(0, rpm_limit),
                reset_epoch=0,
                unlimited=rpm_unlimited,
                fail_open=True,
                tpm_limit=max(0, tpm_limit),
                tpm_remaining=max(0, tpm_limit),
                tpm_reserved=0,
                tpm_unlimited=tpm_unlimited,
            )

        keys = [rpm_bucket_key(api_key.id), tpm_bucket_key(api_key.id)]
        args = [
            max(0, rpm_limit),
            rpm_cost,
            max(0, tpm_limit),
            effective_tpm_cost,
            RATE_LIMIT_WINDOW_MS,
            RATE_LIMIT_BUCKET_TTL_SECONDS,
        ]

        try:
            raw_reply = await self._run_lua(
                redis_client, "admit", ADMIT_RPM_TPM_LUA, keys, args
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
                limit=max(0, rpm_limit),
                remaining=max(0, rpm_limit),
                reset_epoch=0,
                unlimited=rpm_unlimited,
                fail_open=True,
                tpm_limit=max(0, tpm_limit),
                tpm_remaining=max(0, tpm_limit),
                tpm_reserved=0,
                tpm_unlimited=tpm_unlimited,
            )

        self.backoff.record_success()
        allowed = bool(int(raw_reply[0]))
        rpm_remaining = max(0, int(raw_reply[1]))
        rpm_retry_ms = max(0, int(raw_reply[2]))
        rpm_reset = max(0, int(raw_reply[3]))
        tpm_remaining = max(0, int(raw_reply[4]))
        tpm_retry_ms = max(0, int(raw_reply[5]))
        tpm_reset = max(0, int(raw_reply[6]))
        rejected_code = int(raw_reply[7])

        rejected_map = {0: None, 1: "rpm", 2: "tpm", 3: "both"}
        rejected_by = rejected_map.get(rejected_code)

        retry_after_ms = max(rpm_retry_ms, tpm_retry_ms) if not allowed else 0
        retry_after_seconds = math.ceil(retry_after_ms / 1000.0) if not allowed else 0
        if not allowed and retry_after_seconds < 1:
            retry_after_seconds = 1

        if rejected_by == "tpm":
            reset_epoch = tpm_reset
        elif rejected_by == "rpm":
            reset_epoch = rpm_reset
        else:
            reset_epoch = max(rpm_reset, tpm_reset)

        return RateLimitResult(
            allowed=allowed,
            limit=max(0, rpm_limit),
            remaining=rpm_remaining,
            reset_epoch=reset_epoch,
            retry_after_seconds=retry_after_seconds,
            unlimited=rpm_unlimited,
            tpm_limit=max(0, tpm_limit),
            tpm_remaining=tpm_remaining,
            tpm_reserved=effective_tpm_cost if allowed else 0,
            tpm_unlimited=tpm_unlimited,
            rejected_by=rejected_by,
        )

    async def refund_tpm(
        self,
        redis_client: Redis | None,
        api_key: AuthenticatedKey,
        *,
        reserved_tokens: int,
        actual_tokens: int,
    ) -> tuple[int, int] | None:
        """Reconcile the TPM bucket after completion by refunding unused reserved tokens."""
        tpm_limit = api_key.tpm_limit if api_key.tpm_limit is not None else 0
        if tpm_limit <= 0 or reserved_tokens <= 0:
            return None

        delta = reserved_tokens - max(0, actual_tokens)
        if delta <= 0:
            # Approximate by design: no extra debit if actual usage slightly exceeds reservation.
            return None

        if redis_client is None or self.backoff.should_skip():
            return None

        keys = [tpm_bucket_key(api_key.id)]
        args = [tpm_limit, delta, RATE_LIMIT_WINDOW_MS, RATE_LIMIT_BUCKET_TTL_SECONDS]
        try:
            raw_reply = await self._run_lua(
                redis_client, "refund", TPM_REFUND_LUA, keys, args
            )
        except (RedisError, OSError) as exc:
            self.backoff.record_failure()
            logger.warning(
                "rate_limit_tpm_refund_failed",
                api_key_id=str(api_key.id),
                error=str(exc),
            )
            return None

        self.backoff.record_success()
        return max(0, int(raw_reply[0])), max(0, int(raw_reply[1]))
