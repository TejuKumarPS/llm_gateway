"""Redis-backed per-(provider, model) circuit breaker with atomic Lua transitions."""

import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import structlog
from redis.exceptions import RedisError

from app.core.config import CandidateConfig, ModelsConfig
from app.core.redis_backoff import RedisBackoff

if TYPE_CHECKING:
    from app.metrics import GatewayMetrics

logger = structlog.get_logger(__name__)

CIRCUIT_KEY_PREFIX = "gw:cb:"

# Atomic pre-attempt state check and half-open probe lease acquisition.
# KEYS[1]: gw:cb:{provider}:{model}
# ARGV[1]: open_seconds_ms (unused here; kept for symmetry)
# ARGV[2]: probe_timeout_ms
# ARGV[3]: new_probe_token
# ARGV[4]: key_ttl_seconds
# Returns: {allowed (1|0), observed_state, from_state, to_state, acquired_probe_token, rem_open_ms}
CB_CHECK_AND_ACQUIRE_LUA = """
local t = redis.call("TIME")
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local vals = redis.call(
    "HMGET", KEYS[1], "state", "open_until_ms", "probe_token", "probe_expires_ms"
)
local state = vals[1] or "closed"
local open_until_ms = tonumber(vals[2]) or 0
local probe_token = vals[3] or ""
local probe_expires_ms = tonumber(vals[4]) or 0
local key_ttl = tonumber(ARGV[4]) or 3600
local probe_timeout_ms = tonumber(ARGV[2]) or 10000

if state == "open" then
    if now_ms < open_until_ms then
        local rem = open_until_ms - now_ms
        return {0, "open", "", "", "", tostring(rem)}
    end
    local exp = now_ms + probe_timeout_ms
    redis.call("HSET", KEYS[1],
        "state", "half_open",
        "open_until_ms", "0",
        "probe_token", ARGV[3],
        "probe_expires_ms", tostring(exp)
    )
    redis.call("EXPIRE", KEYS[1], key_ttl)
    return {1, "half_open", "open", "half_open", ARGV[3], "0"}
end

if state == "half_open" then
    if probe_token ~= "" and now_ms < probe_expires_ms then
        local rem = probe_expires_ms - now_ms
        return {0, "half_open", "", "", "", tostring(rem)}
    end
    local exp = now_ms + probe_timeout_ms
    redis.call("HSET", KEYS[1],
        "state", "half_open",
        "probe_token", ARGV[3],
        "probe_expires_ms", tostring(exp)
    )
    redis.call("EXPIRE", KEYS[1], key_ttl)
    return {1, "half_open", "", "", ARGV[3], "0"}
end

return {1, "closed", "", "", "", "0"}
"""

# Read-only check used for downstream candidate reservation without stealing probe leases.
# KEYS[1]: gw:cb:{provider}:{model}
# Returns: 1 if currently open or half_open with active probe lease, else 0.
CB_PEEK_LUA = """
local t = redis.call("TIME")
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local vals = redis.call(
    "HMGET", KEYS[1], "state", "open_until_ms", "probe_token", "probe_expires_ms"
)
local state = vals[1] or "closed"
local open_until_ms = tonumber(vals[2]) or 0
local probe_token = vals[3] or ""
local probe_expires_ms = tonumber(vals[4]) or 0
if state == "open" and now_ms < open_until_ms then
    return 1
end
if state == "half_open" and probe_token ~= "" and now_ms < probe_expires_ms then
    return 1
end
return 0
"""

# Atomic outcome recording (per attempt, including retries and probe resolution).
# KEYS[1]: gw:cb:{provider}:{model}
# ARGV[1]: is_failure ("1" | "0")
# ARGV[2]: probe_token ("" if not a probe)
# ARGV[3]: failure_threshold
# ARGV[4]: error_rate_threshold
# ARGV[5]: window_size
# ARGV[6]: min_samples
# ARGV[7]: open_seconds_ms
# ARGV[8]: key_ttl_seconds
# Returns: {new_state, from_state, to_state, probe_result}
CB_RECORD_RESULT_LUA = """
local t = redis.call("TIME")
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)

local is_failure = ARGV[1] == "1"
local caller_token = ARGV[2] or ""
local failure_threshold = tonumber(ARGV[3]) or 5
local error_rate_threshold = tonumber(ARGV[4]) or 0.5
local window_size = tonumber(ARGV[5]) or 20
local min_samples = tonumber(ARGV[6]) or 10
local open_seconds_ms = tonumber(ARGV[7]) or 30000
local key_ttl = tonumber(ARGV[8]) or 3600

local vals = redis.call(
    "HMGET", KEYS[1], "state", "consecutive_failures", "open_until_ms", "probe_token", "window"
)
local state = vals[1] or "closed"
local consec = tonumber(vals[2]) or 0
local cur_probe_token = vals[4] or ""
local window = vals[5] or ""

if state == "half_open" then
    if caller_token == "" or caller_token ~= cur_probe_token then
        return {"half_open", "", "", ""}
    end
    if not is_failure then
        redis.call("HSET", KEYS[1],
            "state", "closed",
            "consecutive_failures", "0",
            "open_until_ms", "0",
            "probe_token", "",
            "probe_expires_ms", "0",
            "window", ""
        )
        redis.call("EXPIRE", KEYS[1], key_ttl)
        return {"closed", "half_open", "closed", "success"}
    else
        local new_open_until = now_ms + open_seconds_ms
        redis.call("HSET", KEYS[1],
            "state", "open",
            "consecutive_failures", tostring(consec + 1),
            "open_until_ms", tostring(new_open_until),
            "probe_token", "",
            "probe_expires_ms", "0"
        )
        redis.call("EXPIRE", KEYS[1], key_ttl)
        return {"open", "half_open", "open", "failure"}
    end
end

if state == "open" then
    if is_failure then
        consec = consec + 1
    else
        consec = 0
    end
    local bit = is_failure and "1" or "0"
    window = window .. bit
    if #window > window_size then
        window = string.sub(window, -window_size)
    end
    redis.call("HSET", KEYS[1],
        "consecutive_failures", tostring(consec),
        "window", window
    )
    redis.call("EXPIRE", KEYS[1], key_ttl)
    return {"open", "", "", ""}
end

if is_failure then
    consec = consec + 1
else
    consec = 0
end

local bit = is_failure and "1" or "0"
window = window .. bit
if #window > window_size then
    window = string.sub(window, -window_size)
end

local total_samples = #window
local _, fails = string.gsub(window, "1", "1")
local err_rate = 0.0
if total_samples > 0 then
    err_rate = fails / total_samples
end

local should_open = false
if consec >= failure_threshold then
    should_open = true
elseif total_samples >= min_samples and err_rate >= error_rate_threshold then
    should_open = true
end

if should_open then
    local new_open_until = now_ms + open_seconds_ms
    redis.call("HSET", KEYS[1],
        "state", "open",
        "consecutive_failures", tostring(consec),
        "open_until_ms", tostring(new_open_until),
        "probe_token", "",
        "probe_expires_ms", "0",
        "window", window
    )
    redis.call("EXPIRE", KEYS[1], key_ttl)
    return {"open", "closed", "open", ""}
end

redis.call("HSET", KEYS[1],
    "state", "closed",
    "consecutive_failures", tostring(consec),
    "open_until_ms", "0",
    "probe_token", "",
    "probe_expires_ms", "0",
    "window", window
)
redis.call("EXPIRE", KEYS[1], key_ttl)
return {"closed", "", "", ""}
"""

# Release an active half-open probe lease without recording a sample (e.g., 400/499).
# KEYS[1]: gw:cb:{provider}:{model}
# ARGV[1]: probe_token
CB_RELEASE_PROBE_LUA = """
local state = redis.call("HGET", KEYS[1], "state")
if state == "half_open" then
    local cur = redis.call("HGET", KEYS[1], "probe_token") or ""
    if ARGV[1] ~= "" and cur == ARGV[1] then
        redis.call("HSET", KEYS[1], "probe_token", "", "probe_expires_ms", "0")
        return 1
    end
end
return 0
"""

# Inspect current state for admin API without side effects.
# KEYS[1]: gw:cb:{provider}:{model}
# Returns: {state, consecutive_failures, open_until_ms, fails_count, total_samples}
CB_READ_STATUS_LUA = """
local vals = redis.call(
    "HMGET", KEYS[1], "state", "consecutive_failures", "open_until_ms", "window"
)
local state = vals[1] or "closed"
local consec = vals[2] or "0"
local open_until_ms = vals[3] or "0"
local window = vals[4] or ""
local total_samples = #window
local _, fails = string.gsub(window, "1", "1")
return {state, consec, open_until_ms, tostring(fails), tostring(total_samples)}
"""

# Force a circuit closed cleanly from the admin API.
# KEYS[1]: gw:cb:{provider}:{model}
# ARGV[1]: key_ttl_seconds
# Returns: previous state ("closed" | "half_open" | "open")
CB_RESET_LUA = """
local prev = redis.call("HGET", KEYS[1], "state") or "closed"
redis.call("HSET", KEYS[1],
    "state", "closed",
    "consecutive_failures", "0",
    "open_until_ms", "0",
    "probe_token", "",
    "probe_expires_ms", "0",
    "window", ""
)
redis.call("EXPIRE", KEYS[1], tonumber(ARGV[1]) or 3600)
return prev
"""


def circuit_redis_key(provider: str, model: str) -> str:
    """Return the canonical Redis key for a `(provider, model)` circuit."""
    return f"{CIRCUIT_KEY_PREFIX}{provider}:{model}"


def configured_candidates(models_config: ModelsConfig) -> list[CandidateConfig]:
    """Return unique configured `(provider, model)` candidates in config order."""
    seen: set[tuple[str, str]] = set()
    ordered: list[CandidateConfig] = []
    for alias in models_config.aliases.values():
        for cand in alias.candidates:
            pair = (cand.provider, cand.model)
            if pair not in seen:
                seen.add(pair)
                ordered.append(cand)
    return ordered


def _decode_str(raw: Any, default: str = "") -> str:
    if raw is None:
        return default
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


@dataclass(slots=True)
class CircuitAcquireDecision:
    """Decision returned when entering a candidate."""

    skip: bool
    state: str
    is_probe: bool = False
    probe_token: str = ""
    remaining_open_seconds: float = 0.0


@dataclass(slots=True)
class CircuitStatus:
    """Inspectable status snapshot for a single `(provider, model)` circuit."""

    provider: str
    model: str
    state: str
    open_until: str | None
    consecutive_failures: int
    error_rate: float


class CircuitBreaker:
    """Redis-backed per-(provider, model) circuit breaker with Lua state transitions."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        failure_threshold: int = 5,
        error_rate_threshold: float = 0.5,
        window_size: int = 20,
        min_samples: int = 10,
        open_seconds: float = 30.0,
        probe_timeout_seconds: float = 10.0,
        window_attempt_timeout_seconds: float = 25.0,
        redis_client: Any = None,
        redis_backoff: RedisBackoff | None = None,
        metrics: "GatewayMetrics | None" = None,
    ) -> None:
        self.enabled = enabled
        self.failure_threshold = max(1, int(failure_threshold))
        self.error_rate_threshold = min(1.0, max(0.0, float(error_rate_threshold)))
        self.window_size = max(1, int(window_size))
        self.min_samples = max(1, int(min_samples))
        self.open_seconds = max(0.05, float(open_seconds))
        self.probe_timeout_seconds = max(0.05, float(probe_timeout_seconds))
        self.window_attempt_timeout_seconds = max(0.05, float(window_attempt_timeout_seconds))
        self.redis_client = redis_client
        self.redis_backoff = redis_backoff or RedisBackoff()
        self.metrics = metrics
        self._scripts: WeakKeyDictionary[Any, dict[str, Any]] = WeakKeyDictionary()

    @property
    def window_refill_seconds(self) -> float:
        """Worst-case duration to refill `window_size` samples at candidate attempt timeout."""
        return self.window_size * self.window_attempt_timeout_seconds

    @property
    def key_ttl_seconds(self) -> int:
        """Redis TTL guaranteed > open_seconds + probe_timeout_seconds + window_refill_seconds."""
        min_safe = math.ceil(
            self.open_seconds + self.probe_timeout_seconds + self.window_refill_seconds
        )
        return max(3600, min_safe * 2 + 60)

    def _get_script(self, redis_client: Any, name: str, lua_source: str) -> Any:
        bucket = self._scripts.get(redis_client)
        if bucket is None:
            bucket = {}
            self._scripts[redis_client] = bucket
        script = bucket.get(name)
        if script is None:
            script = redis_client.register_script(lua_source)
            bucket[name] = script
        return script

    async def _eval_lua(
        self,
        name: str,
        lua_source: str,
        numkeys: int,
        *keys_and_args: Any,
    ) -> Any:
        client = self.redis_client
        if client is None:
            return None
        register = getattr(client, "register_script", None)
        if callable(register):
            script = self._get_script(client, name, lua_source)
            return await script(
                keys=list(keys_and_args[:numkeys]),
                args=list(keys_and_args[numkeys:]),
            )
        return None

    def _handle_redis_error(self, candidate_desc: str, exc: Exception) -> None:
        self.redis_backoff.record_failure()
        if self.metrics is not None:
            self.metrics.inc_circuit_redis_error()
        logger.warning("circuit_breaker_redis_error", target=candidate_desc, error=str(exc))

    async def acquire_candidate(self, candidate: CandidateConfig) -> CircuitAcquireDecision:
        """Atomically evaluate whether to run `candidate` (and claim a half-open probe if due)."""
        if not self.enabled:
            return CircuitAcquireDecision(skip=False, state="closed")

        if self.redis_client is None:
            return CircuitAcquireDecision(skip=False, state="closed")

        if self.redis_backoff.should_skip():
            if self.metrics is not None:
                self.metrics.inc_circuit_redis_error()
                self.metrics.record_circuit_state(
                    provider=candidate.provider, model=candidate.model, state="closed"
                )
            return CircuitAcquireDecision(skip=False, state="closed")

        key = circuit_redis_key(candidate.provider, candidate.model)
        open_ms = max(1, round(self.open_seconds * 1000.0))
        probe_ms = max(1, round(self.probe_timeout_seconds * 1000.0))
        new_token = uuid.uuid4().hex

        try:
            raw = await self._eval_lua(
                "acquire",
                CB_CHECK_AND_ACQUIRE_LUA,
                1,
                key,
                open_ms,
                probe_ms,
                new_token,
                self.key_ttl_seconds,
            )
        except (RedisError, OSError, TimeoutError) as exc:
            self._handle_redis_error(f"{candidate.provider}/{candidate.model}", exc)
            if self.metrics is not None:
                self.metrics.record_circuit_state(
                    provider=candidate.provider, model=candidate.model, state="closed"
                )
            return CircuitAcquireDecision(skip=False, state="closed")

        if not isinstance(raw, (list, tuple)) or len(raw) < 6:
            return CircuitAcquireDecision(skip=False, state="closed")

        self.redis_backoff.record_success()
        allowed = int(raw[0]) == 1
        observed_state = _decode_str(raw[1], "closed")
        from_state = _decode_str(raw[2])
        to_state = _decode_str(raw[3])
        acquired_token = _decode_str(raw[4])
        rem_ms = int(_decode_str(raw[5], "0") or 0)

        if self.metrics is not None:
            self.metrics.record_circuit_state(
                provider=candidate.provider, model=candidate.model, state=observed_state
            )
        if from_state and to_state:
            if self.metrics is not None:
                self.metrics.record_circuit_transition(
                    provider=candidate.provider,
                    model=candidate.model,
                    from_state=from_state,
                    to_state=to_state,
                )
            logger.warning(
                "circuit_breaker_transition",
                provider=candidate.provider,
                model=candidate.model,
                from_state=from_state,
                to_state=to_state,
                reason="open_period_elapsed",
            )

        if not allowed:
            if self.metrics is not None:
                self.metrics.record_circuit_skipped(
                    provider=candidate.provider, model=candidate.model
                )
            return CircuitAcquireDecision(
                skip=True,
                state=observed_state,
                remaining_open_seconds=max(0.0, rem_ms / 1000.0),
            )

        return CircuitAcquireDecision(
            skip=False,
            state=observed_state,
            is_probe=bool(acquired_token),
            probe_token=acquired_token,
        )

    async def should_skip_candidate(self, candidate: CandidateConfig) -> bool:
        """Async S18 hook backed by the Redis circuit breaker."""
        decision = await self.acquire_candidate(candidate)
        return decision.skip

    async def peek_will_skip(self, candidate: CandidateConfig) -> bool:
        """Read-only check for remaining-candidate attempt budget (never takes probe leases)."""
        if not self.enabled or self.redis_client is None or self.redis_backoff.should_skip():
            return False
        key = circuit_redis_key(candidate.provider, candidate.model)
        try:
            raw = await self._eval_lua("peek", CB_PEEK_LUA, 1, key)
        except (RedisError, OSError, TimeoutError) as exc:
            self._handle_redis_error(f"{candidate.provider}/{candidate.model}", exc)
            return False
        if not isinstance(raw, int | bytes | str):
            return False
        self.redis_backoff.record_success()
        try:
            return int(raw) == 1
        except (TypeError, ValueError):
            return False

    async def record_attempt_result(
        self,
        candidate: CandidateConfig,
        *,
        is_failure: bool,
        probe_token: str = "",
    ) -> None:
        """Record one upstream attempt outcome (or half-open probe outcome) atomically."""
        if not self.enabled or self.redis_client is None:
            return
        if self.redis_backoff.should_skip():
            if self.metrics is not None:
                self.metrics.inc_circuit_redis_error()
            return

        key = circuit_redis_key(candidate.provider, candidate.model)
        open_ms = max(1, round(self.open_seconds * 1000.0))
        try:
            raw = await self._eval_lua(
                "record",
                CB_RECORD_RESULT_LUA,
                1,
                key,
                "1" if is_failure else "0",
                probe_token,
                self.failure_threshold,
                f"{self.error_rate_threshold:.6f}",
                self.window_size,
                self.min_samples,
                open_ms,
                self.key_ttl_seconds,
            )
        except (RedisError, OSError, TimeoutError) as exc:
            self._handle_redis_error(f"{candidate.provider}/{candidate.model}", exc)
            return

        if not isinstance(raw, (list, tuple)) or len(raw) < 4:
            return

        new_state = _decode_str(raw[0], "")
        if new_state not in {"closed", "half_open", "open"}:
            return
        self.redis_backoff.record_success()
        from_state = _decode_str(raw[1])
        to_state = _decode_str(raw[2])
        probe_result = _decode_str(raw[3])

        if self.metrics is not None:
            self.metrics.record_circuit_state(
                provider=candidate.provider, model=candidate.model, state=new_state
            )
            if probe_result:
                self.metrics.record_circuit_probe(
                    provider=candidate.provider, model=candidate.model, result=probe_result
                )

        if from_state and to_state:
            if self.metrics is not None:
                self.metrics.record_circuit_transition(
                    provider=candidate.provider,
                    model=candidate.model,
                    from_state=from_state,
                    to_state=to_state,
                )
            reason = (
                "probe_success"
                if probe_result == "success"
                else ("probe_failure" if probe_result == "failure" else "threshold_exceeded")
            )
            logger.warning(
                "circuit_breaker_transition",
                provider=candidate.provider,
                model=candidate.model,
                from_state=from_state,
                to_state=to_state,
                reason=reason,
            )

    async def release_probe(self, candidate: CandidateConfig, probe_token: str) -> None:
        """Release a half-open probe lease on excluded results (400/413/422/499) uncounted."""
        if not self.enabled or not probe_token or self.redis_client is None:
            return
        if self.redis_backoff.should_skip():
            return
        key = circuit_redis_key(candidate.provider, candidate.model)
        try:
            await self._eval_lua("release", CB_RELEASE_PROBE_LUA, 1, key, probe_token)
            self.redis_backoff.record_success()
        except (RedisError, OSError, TimeoutError) as exc:
            self._handle_redis_error(f"{candidate.provider}/{candidate.model}", exc)

    async def get_status(self, candidate: CandidateConfig) -> CircuitStatus:
        """Return current Redis state for a configured `(provider, model)` candidate."""
        if not self.enabled or self.redis_client is None or self.redis_backoff.should_skip():
            return CircuitStatus(
                provider=candidate.provider,
                model=candidate.model,
                state="closed",
                open_until=None,
                consecutive_failures=0,
                error_rate=0.0,
            )

        key = circuit_redis_key(candidate.provider, candidate.model)
        try:
            raw = await self._eval_lua("read_status", CB_READ_STATUS_LUA, 1, key)
        except (RedisError, OSError, TimeoutError) as exc:
            self._handle_redis_error(f"{candidate.provider}/{candidate.model}", exc)
            return CircuitStatus(
                provider=candidate.provider,
                model=candidate.model,
                state="closed",
                open_until=None,
                consecutive_failures=0,
                error_rate=0.0,
            )

        if not isinstance(raw, (list, tuple)) or len(raw) < 5:
            return CircuitStatus(
                provider=candidate.provider,
                model=candidate.model,
                state="closed",
                open_until=None,
                consecutive_failures=0,
                error_rate=0.0,
            )

        state = _decode_str(raw[0], "closed")
        if state not in {"closed", "half_open", "open"}:
            return CircuitStatus(
                provider=candidate.provider,
                model=candidate.model,
                state="closed",
                open_until=None,
                consecutive_failures=0,
                error_rate=0.0,
            )
        self.redis_backoff.record_success()
        consec = int(_decode_str(raw[1], "0") or 0)
        open_until_ms = int(_decode_str(raw[2], "0") or 0)
        fails = int(_decode_str(raw[3], "0") or 0)
        total = int(_decode_str(raw[4], "0") or 0)

        open_until_iso: str | None = None
        if state == "open" and open_until_ms > 0:
            open_until_iso = datetime.fromtimestamp(
                open_until_ms / 1000.0, tz=UTC
            ).isoformat()

        error_rate = round(fails / total, 4) if total > 0 else 0.0
        if self.metrics is not None:
            self.metrics.record_circuit_state(
                provider=candidate.provider, model=candidate.model, state=state
            )

        return CircuitStatus(
            provider=candidate.provider,
            model=candidate.model,
            state=state,
            open_until=open_until_iso,
            consecutive_failures=consec,
            error_rate=error_rate,
        )

    async def list_statuses(self, models_config: ModelsConfig) -> list[CircuitStatus]:
        """Return circuit statuses for all configured `(provider, model)` candidates."""
        statuses: list[CircuitStatus] = []
        for cand in configured_candidates(models_config):
            statuses.append(await self.get_status(cand))
        return statuses

    async def reset_circuit(self, provider: str, model: str) -> str:
        """Force a configured circuit to `closed` and return its prior state."""
        if self.redis_client is None:
            if self.metrics is not None:
                self.metrics.record_circuit_state(provider=provider, model=model, state="closed")
            return "closed"

        key = circuit_redis_key(provider, model)
        try:
            raw_prev = await self._eval_lua(
                "reset", CB_RESET_LUA, 1, key, self.key_ttl_seconds
            )
            self.redis_backoff.record_success()
            prev = _decode_str(raw_prev, "closed")
        except (RedisError, OSError, TimeoutError) as exc:
            self._handle_redis_error(f"{provider}/{model}", exc)
            prev = "closed"

        if self.metrics is not None:
            self.metrics.record_circuit_state(provider=provider, model=model, state="closed")
            if prev != "closed":
                self.metrics.record_circuit_transition(
                    provider=provider,
                    model=model,
                    from_state=prev,
                    to_state="closed",
                )
        if prev != "closed":
            logger.warning(
                "circuit_breaker_transition",
                provider=provider,
                model=model,
                from_state=prev,
                to_state="closed",
                reason="admin_reset",
            )
        return prev
