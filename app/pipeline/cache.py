"""Exact-match Redis response cache with LRU eviction, per-key isolation, and SSE replay."""

import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.redis_backoff import RedisBackoff

logger = structlog.get_logger(__name__)

EXACT_CACHE_KEY_PREFIX = "gw:cache:exact:"
EXACT_CACHE_LRU_KEY = "gw:cache:exact:lru"
ELIGIBLE_FINISH_REASONS = frozenset({"stop", "length"})

# Explicit ignore list of top-level fields that cannot affect model output
# (or are hashed via normalized `model_alias` and `messages`). All other request
# body fields — including unknown or vendor-specific fields — are hashed so they
# can only cause cache misses, never wrong hits.
CACHE_KEY_IGNORED_FIELDS = frozenset({"model", "messages", "stream", "stream_options", "user"})
_NON_OUTPUT_PARAMS = CACHE_KEY_IGNORED_FIELDS

# Atomic GET + LRU recency touch.
# KEYS[1]: gw:cache:exact:{hash}
# KEYS[2]: gw:cache:exact:lru
# ARGV[1]: hash
CACHE_GET_LUA = """
local val = redis.call("GET", KEYS[1])
if not val then
    redis.call("ZREM", KEYS[2], ARGV[1])
    return nil
end
local t = redis.call("TIME")
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call("ZADD", KEYS[2], now_ms, ARGV[1])
return val
"""

# Atomic SET with stale-score TTL sweep + TTL expiry + LRU index update + bounded eviction.
# KEYS[1]: gw:cache:exact:{hash}
# KEYS[2]: gw:cache:exact:lru
# ARGV[1]: hash
# ARGV[2]: serialized JSON payload
# ARGV[3]: ttl_seconds
# ARGV[4]: max_entries
CACHE_SET_LUA = """
local ttl = tonumber(ARGV[3])
local max_entries = tonumber(ARGV[4])
local t = redis.call("TIME")
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call("ZREMRANGEBYSCORE", KEYS[2], "-inf", now_ms - (ttl * 1000) - 1)
redis.call("SET", KEYS[1], ARGV[2], "EX", ttl)
redis.call("ZADD", KEYS[2], now_ms, ARGV[1])
if max_entries > 0 then
    local total = redis.call("ZCARD", KEYS[2])
    if total > max_entries then
        local excess = total - max_entries
        local evicted = redis.call("ZPOPMIN", KEYS[2], excess)
        for i = 1, #evicted, 2 do
            redis.call("DEL", "gw:cache:exact:" .. evicted[i])
        end
    end
end
return 1
"""


def _normalize_content(content: Any) -> Any:
    """Normalize string or multimodal message content deterministically."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        normalized_parts: list[Any] = []
        for part in content:
            if isinstance(part, dict):
                cleaned = {
                    k: (v.strip() if k == "text" and isinstance(v, str) else v)
                    for k, v in part.items()
                }
                normalized_parts.append(cleaned)
            else:
                normalized_parts.append(part)
        return normalized_parts
    return content


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Produce a canonical message list while preserving order and casing."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        entry: dict[str, Any] = {}
        for k, v in msg.items():
            if k == "content":
                entry[k] = _normalize_content(v)
            else:
                entry[k] = v
        normalized.append(entry)
    return normalized


def _normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return float(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return {k: _normalize_value(v) for k, v in sorted(value.items()) if v is not None}
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    return value


def extract_sampling_params(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Extract all output-affecting request parameters in canonical sorted form."""
    params: dict[str, Any] = {}
    for key, value in raw_payload.items():
        if key in _NON_OUTPUT_PARAMS or value is None:
            continue
        if key == "temperature" and isinstance(value, (int, float)):
            params[key] = float(value)
        else:
            params[key] = _normalize_value(value)
    return dict(sorted(params.items()))


def build_params_hash(raw_payload: dict[str, Any]) -> str:
    """Return SHA-256 hex digest of canonical output-affecting request parameters."""
    encoded = json.dumps(
        extract_sampling_params(raw_payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_exact_cache_hash(
    *,
    cache_namespace: str,
    model_alias: str,
    messages: list[dict[str, Any]],
    raw_payload: dict[str, Any],
) -> str:
    """Return SHA-256 hex digest of namespace, model alias, messages, and output params."""
    canonical_obj = {
        "namespace": cache_namespace,
        "model_alias": model_alias,
        "messages": normalize_messages(messages),
        "params": extract_sampling_params(raw_payload),
    }
    encoded = json.dumps(
        canonical_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def exact_cache_redis_key(entry_hash: str) -> str:
    """Return the Redis key (`gw:cache:exact:{hash}`) for an exact cache entry."""
    return f"{EXACT_CACHE_KEY_PREFIX}{entry_hash}"


@dataclass(slots=True, frozen=True)
class CacheEligibility:
    """Result of pre-lookup request cache eligibility evaluation."""

    eligible: bool
    reason: str | None = None


def evaluate_request_eligibility(
    *,
    temperature: float | None,
    raw_payload: dict[str, Any],
    cache_header: str | None,
    max_temperature: float,
) -> CacheEligibility:
    """Evaluate FR-5.4 request eligibility rules for exact caching."""
    if cache_header:
        directives = {part.strip().lower() for part in cache_header.split(",") if part.strip()}
        if "bypass" in directives or "no-store" in directives:
            return CacheEligibility(eligible=False, reason="header_bypass")

    if raw_payload.get("tools") or raw_payload.get("tool_choice") is not None:
        return CacheEligibility(eligible=False, reason="tools_present")
    if raw_payload.get("functions") or raw_payload.get("function_call") is not None:
        return CacheEligibility(eligible=False, reason="tools_present")

    # OpenAI default temperature when omitted is 1.0 (non-deterministic).
    effective_temp = float(temperature) if temperature is not None else 1.0
    if effective_temp > max_temperature:
        return CacheEligibility(eligible=False, reason="temperature_too_high")

    return CacheEligibility(eligible=True)


def is_response_cacheable(response: dict[str, Any]) -> bool:
    """Verify completion response finished normally (`stop` or `length`) with choices."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0]
    if not isinstance(first, dict):
        return False
    finish_reason = first.get("finish_reason")
    return finish_reason in ELIGIBLE_FINISH_REASONS


_CHUNK_SPLIT_RE = re.compile(r"\S+\s*")


async def replay_cached_sse(
    cached_response: dict[str, Any],
    *,
    include_usage: bool,
    chunk_delay_ms: float = 0.0,
) -> AsyncIterator[bytes]:
    """Replay a stored `chat.completion` JSON response as an OpenAI SSE stream."""
    completion_id = str(cached_response.get("id") or "chatcmpl-cached")
    created = int(cached_response.get("created") or 0)
    model = str(cached_response.get("model") or "cached")
    choices = cached_response.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    role = str(msg.get("role") or "assistant")
    content = msg.get("content")
    finish_reason = str(first.get("finish_reason") or "stop")

    def _sse(payload: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(payload)}\n\n".encode()

    yield _sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": role, "content": ""},
                    "finish_reason": None,
                }
            ],
        }
    )

    if isinstance(content, str) and content:
        pieces = _CHUNK_SPLIT_RE.findall(content) or [content]
        for piece in pieces:
            if chunk_delay_ms > 0:
                await asyncio.sleep(chunk_delay_ms / 1000.0)
            yield _sse(
                {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
            )

    yield _sse(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
    )

    if include_usage and isinstance(cached_response.get("usage"), dict):
        yield _sse(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": cached_response["usage"],
            }
        )

    yield b"data: [DONE]\n\n"


class ExactCache:
    """Redis-backed exact-match response cache with TTL, LRU eviction, and outage backoff."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 86400,
        max_entries: int = 10_000,
        max_entry_bytes: int = 524_288,
        backoff: RedisBackoff | None = None,
    ) -> None:
        self.ttl_seconds = max(1, ttl_seconds)
        self.max_entries = max(1, max_entries)
        self.max_entry_bytes = max(1, max_entry_bytes)
        self.backoff = backoff or RedisBackoff()
        self._scripts: dict[str, WeakKeyDictionary[Any, Any]] = {
            "get": WeakKeyDictionary(),
            "set": WeakKeyDictionary(),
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
        args: list[Any],
    ) -> Any:
        script = self._get_script(redis_client, name, lua_source)
        if script is not None:
            return await script(keys=keys, args=args)
        return await redis_client.eval(  # type: ignore[misc]
            lua_source, len(keys), *keys, *args
        )

    async def get(self, redis_client: Redis | None, entry_hash: str) -> dict[str, Any] | None:
        """Look up a cached completion by hash, failing open if Redis is unavailable."""
        if redis_client is None or self.backoff.should_skip():
            return None

        key = exact_cache_redis_key(entry_hash)
        try:
            raw = await self._run_lua(
                redis_client,
                "get",
                CACHE_GET_LUA,
                [key, EXACT_CACHE_LRU_KEY],
                [entry_hash],
            )
            self.backoff.record_success()
        except (RedisError, OSError) as exc:
            self.backoff.record_failure()
            logger.warning("exact_cache_get_failed_open", error=str(exc))
            return None

        if raw is None:
            return None
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None

    async def set(
        self,
        redis_client: Redis | None,
        entry_hash: str,
        response: dict[str, Any],
    ) -> bool:
        """Store an eligible completion response in Redis with TTL and LRU eviction."""
        if not is_response_cacheable(response):
            return False
        if redis_client is None or self.backoff.should_skip():
            return False

        key = exact_cache_redis_key(entry_hash)
        serialized = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
        size_bytes = len(serialized.encode("utf-8"))
        if size_bytes > self.max_entry_bytes:
            logger.debug(
                "exact_cache_skip_oversized",
                size_bytes=size_bytes,
                max_entry_bytes=self.max_entry_bytes,
            )
            return False
        try:
            await self._run_lua(
                redis_client,
                "set",
                CACHE_SET_LUA,
                [key, EXACT_CACHE_LRU_KEY],
                [entry_hash, serialized, self.ttl_seconds, self.max_entries],
            )
            self.backoff.record_success()
            return True
        except (RedisError, OSError) as exc:
            self.backoff.record_failure()
            logger.warning("exact_cache_set_failed_open", error=str(exc))
            return False
