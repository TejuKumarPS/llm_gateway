"""Semantic Redis vector cache (all-MiniLM-L6-v2, HNSW cosine, namespace + context tags)."""

import asyncio
import contextlib
import hashlib
import json
import math
import re
import struct
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from weakref import WeakKeyDictionary

import structlog
import tiktoken
from redis.asyncio import Redis
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import RedisError, ResponseError

from app.core.redis_backoff import RedisBackoff
from app.pipeline.cache import is_response_cacheable, normalize_messages
from app.pipeline.semantic_guard import (
    RiskFeatures,
    check_risk_features,
    extract_risk_features,
)

logger = structlog.get_logger(__name__)

_TOKENIZER = tiktoken.get_encoding("cl100k_base")
_TAG_ESCAPE_RE = re.compile(r"([^A-Za-z0-9_])")
DEFAULT_SEMANTIC_DIM = 384

# Atomic semantic HSET + TTL + LRU index maintenance + bounded eviction.
# KEYS[1]: gw:cache:sem:{id}
# KEYS[2]: gw:sem_lru:{index_name}
# ARGV[1]: ttl_seconds
# ARGV[2]: max_entries
# ARGV[3..10]: namespace, context_hash, model_alias, params_hash,
#              embedding, response_json, created_at, guard_features_json
SEMANTIC_STORE_LUA = """
local ttl = tonumber(ARGV[1])
local max_entries = tonumber(ARGV[2])
local t = redis.call("TIME")
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
redis.call("ZREMRANGEBYSCORE", KEYS[2], "-inf", now_ms - (ttl * 1000) - 1)
redis.call(
    "HSET", KEYS[1],
    "namespace", ARGV[3],
    "context_hash", ARGV[4],
    "model_alias", ARGV[5],
    "params_hash", ARGV[6],
    "embedding", ARGV[7],
    "response_json", ARGV[8],
    "created_at", ARGV[9],
    "guard_features_json", ARGV[10]
)
redis.call("EXPIRE", KEYS[1], ttl)
redis.call("ZADD", KEYS[2], now_ms, KEYS[1])
if max_entries > 0 then
    local total = redis.call("ZCARD", KEYS[2])
    if total > max_entries then
        local excess = total - max_entries
        local evicted = redis.call("ZPOPMIN", KEYS[2], excess)
        for i = 1, #evicted, 2 do
            redis.call("DEL", evicted[i])
        end
    end
end
return 1
"""

# Atomic LRU touch on semantic cache hit.
# KEYS[1]: gw:sem_lru:{index_name}
# ARGV[1]: gw:cache:sem:{id}
SEMANTIC_TOUCH_LUA = """
if redis.call("EXISTS", ARGV[1]) == 1 then
    local t = redis.call("TIME")
    local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
    redis.call("ZADD", KEYS[1], now_ms, ARGV[1])
end
return 1
"""


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text_val = item.get("text")
                if item.get("type") in (None, "text") and isinstance(text_val, str):
                    stripped = text_val.strip()
                    if stripped:
                        parts.append(stripped)
            elif isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    parts.append(stripped)
        return "\n".join(parts)
    return ""


def extract_last_user_message(messages: list[dict[str, Any]]) -> tuple[int, str] | None:
    """Return `(index, text)` for the last non-empty `user` message, or `None`."""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if str(msg.get("role") or "").lower() == "user":
            text = _extract_message_text(msg.get("content"))
            if text:
                return idx, text
            return None
    return None


def build_semantic_context_hash(messages: list[dict[str, Any]], *, last_user_idx: int) -> str:
    """Hash system prompt and all earlier turns (everything except the last user message)."""
    normalized = normalize_messages(messages)
    context_messages = [msg for idx, msg in enumerate(normalized) if idx != last_user_idx]
    encoded = json.dumps(
        context_messages,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def truncate_to_token_limit(text: str, max_tokens: int) -> str:
    """Truncate text deterministically to at most `max_tokens` tokens before embedding."""
    if max_tokens <= 0 or not text:
        return ""
    tokens = _TOKENIZER.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    return _TOKENIZER.decode(tokens[:max_tokens])


def escape_tag_value(value: str) -> str:
    """Escape RediSearch TAG punctuation so arbitrary namespace strings match safely."""
    return _TAG_ESCAPE_RE.sub(r"\\\1", value)


def _normalize_vector_bytes(values: list[float], dim: int) -> bytes:
    if len(values) != dim:
        raise ValueError(f"Expected vector dimension {dim}, got {len(values)}")
    norm = math.sqrt(sum(v * v for v in values))
    scaled = [v / norm for v in values] if norm > 0.0 else [0.0] * dim
    return struct.pack(f"<{dim}f", *scaled)


@runtime_checkable
class SemanticEmbedder(Protocol):
    """Protocol implemented by both `SentenceTransformerEmbedder` and test fakes."""

    @property
    def dim(self) -> int: ...

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    async def embed_async(self, text: str) -> bytes: ...


class SentenceTransformerEmbedder:
    """CPU thread-pool SentenceTransformer (`all-MiniLM-L6-v2`) with bounded concurrency."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        dim: int = DEFAULT_SEMANTIC_DIM,
        max_input_tokens: int = 256,
        max_concurrency: int = 4,
    ) -> None:
        self.model_name = model_name
        self._dim = dim
        self.max_input_tokens = max_input_tokens
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._model: Any = None
        self._loaded = False

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load the model on CPU from cache and run a quick warmup encode."""
        if self._loaded and self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.model_name, device="cpu")
        model.encode(["warmup"], normalize_embeddings=True, show_progress_bar=False)
        self._model = model
        self._loaded = True

    def encode_sync(self, text: str) -> bytes:
        """Encode already-truncated text synchronously to normalized little-endian float32 bytes."""
        if not self._loaded or self._model is None:
            raise RuntimeError("SentenceTransformer embedding model is not loaded")
        import numpy as np

        vec = self._model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vec, dtype="<f4").reshape(-1)
        if arr.shape[0] != self._dim:
            raise ValueError(f"Expected embedding dim {self._dim}, got {arr.shape[0]}")
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = (arr / norm).astype("<f4")
        return arr.tobytes()

    async def embed_async(self, text: str) -> bytes:
        """Truncate to token budget and compute embedding on a bounded thread pool."""
        if not self._loaded:
            raise RuntimeError("SentenceTransformer embedding model is not loaded")
        truncated = truncate_to_token_limit(text, self.max_input_tokens)
        async with self._semaphore:
            return await asyncio.to_thread(self.encode_sync, truncated)


class DeterministicFakeEmbedder:
    """Fast, offline deterministic embedder for unit tests and CI without model weights."""

    def __init__(
        self,
        *,
        dim: int = DEFAULT_SEMANTIC_DIM,
        max_input_tokens: int = 256,
        max_concurrency: int = 4,
        vector_map: dict[str, list[float]] | None = None,
        loaded: bool = False,
    ) -> None:
        self._dim = dim
        self.max_input_tokens = max_input_tokens
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._vector_map = dict(vector_map or {})
        self._loaded = loaded

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def encode_sync(self, text: str) -> bytes:
        if not self._loaded:
            raise RuntimeError("DeterministicFakeEmbedder is not loaded")
        if text in self._vector_map:
            return _normalize_vector_bytes(self._vector_map[text], self._dim)

        lowered = re.sub(r"\s+", " ", text.strip().lower())
        if lowered in self._vector_map:
            return _normalize_vector_bytes(self._vector_map[lowered], self._dim)

        counts = [0.0] * self._dim
        tokens = re.findall(r"[a-z0-9]+", lowered)
        features = tokens or ([lowered] if lowered else ["empty"])
        # Char trigrams + word hashes give smooth deterministic cosine similarity for paraphrases
        grams: list[str] = list(features)
        for tok in features:
            if len(tok) >= 3:
                grams.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for feat in grams:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            counts[idx] += sign
        return _normalize_vector_bytes(counts, self._dim)

    async def embed_async(self, text: str) -> bytes:
        if not self._loaded:
            raise RuntimeError("DeterministicFakeEmbedder is not loaded")
        truncated = truncate_to_token_limit(text, self.max_input_tokens)
        async with self._semaphore:
            return await asyncio.to_thread(self.encode_sync, truncated)


@dataclass(slots=True, frozen=True)
class SemanticLookupResult:
    """Result of a semantic cache lookup, retaining query vector for cache write reuse."""

    hit: dict[str, Any] | None = None
    similarity: float | None = None
    query_vector: bytes | None = None
    guard_rejected_reason: str | None = None


class SemanticCache:
    """Redis Stack HNSW cosine vector cache with namespace and context-hash TAG filters."""

    def __init__(
        self,
        *,
        embedder: SemanticEmbedder,
        threshold: float = 0.92,
        ttl_seconds: int = 86400,
        max_entries: int = 10_000,
        max_entry_bytes: int = 524_288,
        index_name: str = "idx:gw_sem_cache",
        key_prefix: str = "gw:cache:sem:",
        redis_backoff: RedisBackoff | None = None,
        embed_backoff: RedisBackoff | None = None,
        enabled: bool = True,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = max(1, ttl_seconds)
        self.max_entries = max(1, max_entries)
        self.max_entry_bytes = max(1, max_entry_bytes)
        self.index_name = index_name
        self.key_prefix = key_prefix
        self.lru_key = f"gw:sem_lru:{index_name}"
        self.redis_backoff = redis_backoff or RedisBackoff()
        self.embed_backoff = embed_backoff or RedisBackoff(
            backoff_seconds=self.redis_backoff.backoff_seconds
        )
        self.enabled = enabled
        self._scripts: dict[str, WeakKeyDictionary[Any, Any]] = {
            "store": WeakKeyDictionary(),
            "touch": WeakKeyDictionary(),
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

    def entry_key(
        self,
        *,
        namespace: str,
        model_alias: str,
        context_hash: str,
        params_hash: str = "",
        last_user_text: str,
    ) -> str:
        """Return deterministic `gw:cache:sem:{id}` key without storing plaintext prompt."""
        raw = json.dumps(
            [namespace, model_alias, context_hash, params_hash, last_user_text.strip()],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()[:32]
        return f"{self.key_prefix}{digest}"

    async def ensure_index(self, redis_client: Redis | None) -> bool:
        """Create the RediSearch HNSW index idempotently on startup."""
        if not self.enabled or redis_client is None:
            return False
        if not callable(getattr(redis_client, "ft", None)):
            return False
        if self.redis_backoff.should_skip():
            return False

        ft_index = redis_client.ft(self.index_name)
        try:
            await ft_index.info()
            self.redis_backoff.record_success()
            return True
        except ResponseError as exc:
            msg = str(exc).lower()
            if "unknown index" not in msg and "no such index" not in msg:
                if "db != 0" in msg or "cannot create index on db" in msg:
                    logger.warning("semantic_cache_index_disabled_non_zero_db", error=str(exc))
                    return False
                self.redis_backoff.record_failure()
                logger.warning("semantic_index_info_failed_open", error=str(exc))
                return False
        except (RedisError, OSError) as exc:
            self.redis_backoff.record_failure()
            logger.warning("semantic_index_info_failed_open", error=str(exc))
            return False

        schema = (
            TagField("namespace"),
            TagField("context_hash"),
            TagField("model_alias"),
            TagField("params_hash"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": self.embedder.dim,
                    "DISTANCE_METRIC": "COSINE",
                },
            ),
        )
        definition = IndexDefinition(prefix=[self.key_prefix], index_type=IndexType.HASH)
        try:
            await ft_index.create_index(schema, definition=definition)
            self.redis_backoff.record_success()
            return True
        except ResponseError as exc:
            msg = str(exc).lower()
            if "index already exists" in msg:
                self.redis_backoff.record_success()
                return True
            if "db != 0" in msg or "cannot create index on db" in msg:
                logger.warning("semantic_cache_index_disabled_non_zero_db", error=str(exc))
                return False
            self.redis_backoff.record_failure()
            logger.warning("semantic_index_create_failed_open", error=str(exc))
            return False
        except (RedisError, OSError) as exc:
            self.redis_backoff.record_failure()
            logger.warning("semantic_index_create_failed_open", error=str(exc))
            return False

    async def _embed_with_backoff(self, text: str) -> bytes | None:
        if not self.enabled or not self.embedder.is_loaded:
            return None
        if self.embed_backoff.should_skip():
            return None
        try:
            vec = await self.embedder.embed_async(text)
            self.embed_backoff.record_success()
            return vec
        except Exception as exc:
            self.embed_backoff.record_failure()
            logger.warning("semantic_embed_failed_open", error=str(exc))
            return None

    async def lookup(
        self,
        redis_client: Redis | None,
        *,
        namespace: str,
        model_alias: str,
        context_hash: str,
        params_hash: str = "",
        last_user_text: str,
    ) -> SemanticLookupResult:
        """Embed `last_user_text` and run KNN=1 cosine lookup filtered by tags."""
        if not self.enabled:
            return SemanticLookupResult()

        vec_bytes = await self._embed_with_backoff(last_user_text)
        if vec_bytes is None:
            return SemanticLookupResult()

        if (
            redis_client is None
            or not callable(getattr(redis_client, "ft", None))
            or self.redis_backoff.should_skip()
        ):
            return SemanticLookupResult(query_vector=vec_bytes)

        filter_expr = (
            f"(@namespace:{{{escape_tag_value(namespace)}}} "
            f"@context_hash:{{{escape_tag_value(context_hash)}}} "
            f"@model_alias:{{{escape_tag_value(model_alias)}}} "
            f"@params_hash:{{{escape_tag_value(params_hash)}}})"
            "=>[KNN 1 @embedding $vec AS score]"
        )
        query = (
            Query(filter_expr)
            .sort_by("score")
            .return_fields(
                "response_json",
                "model_alias",
                "created_at",
                "guard_features_json",
                "score",
            )
            .paging(0, 1)
            .dialect(2)
        )

        ft_index = redis_client.ft(self.index_name)
        try:
            res = await ft_index.search(query, query_params={"vec": vec_bytes})
            self.redis_backoff.record_success()
        except ResponseError as exc:
            msg = str(exc).lower()
            if "no such index" in msg or "unknown index" in msg:
                if await self.ensure_index(redis_client):
                    try:
                        res = await ft_index.search(query, query_params={"vec": vec_bytes})
                        self.redis_backoff.record_success()
                    except (RedisError, OSError) as retry_exc:
                        self.redis_backoff.record_failure()
                        logger.warning("semantic_search_failed_open", error=str(retry_exc))
                        return SemanticLookupResult(query_vector=vec_bytes)
                else:
                    return SemanticLookupResult(query_vector=vec_bytes)
            else:
                self.redis_backoff.record_failure()
                logger.warning("semantic_search_failed_open", error=str(exc))
                return SemanticLookupResult(query_vector=vec_bytes)
        except (RedisError, OSError) as exc:
            self.redis_backoff.record_failure()
            logger.warning("semantic_search_failed_open", error=str(exc))
            return SemanticLookupResult(query_vector=vec_bytes)

        docs = getattr(res, "docs", None) or []
        if not docs:
            return SemanticLookupResult(query_vector=vec_bytes)

        doc = docs[0]
        try:
            distance = float(getattr(doc, "score", 1.0))
        except (TypeError, ValueError):
            return SemanticLookupResult(query_vector=vec_bytes)

        similarity = min(1.0, max(-1.0, 1.0 - distance))
        if similarity < self.threshold:
            return SemanticLookupResult(
                hit=None,
                similarity=similarity,
                query_vector=vec_bytes,
            )

        raw_json = getattr(doc, "response_json", None)
        if not isinstance(raw_json, (str, bytes)):
            return SemanticLookupResult(query_vector=vec_bytes)
        try:
            parsed = json.loads(raw_json)
        except ValueError:
            return SemanticLookupResult(query_vector=vec_bytes)
        if not isinstance(parsed, dict):
            return SemanticLookupResult(query_vector=vec_bytes)

        raw_features = getattr(doc, "guard_features_json", None)
        if isinstance(raw_features, (str, bytes)) and raw_features:
            try:
                parsed_features = json.loads(raw_features)
                if isinstance(parsed_features, dict):
                    cached_features = RiskFeatures.from_dict(parsed_features)
                    query_features = extract_risk_features(last_user_text)
                    decision = check_risk_features(cached_features, query_features)
                    if not decision.allowed:
                        logger.info(
                            "guard_rejected",
                            reason=decision.reason,
                            similarity_score=round(similarity, 6),
                        )
                        return SemanticLookupResult(
                            hit=None,
                            similarity=similarity,
                            query_vector=vec_bytes,
                            guard_rejected_reason=decision.reason,
                        )
            except ValueError:
                pass

        doc_id = getattr(doc, "id", None)
        if isinstance(doc_id, str) and doc_id:
            with contextlib.suppress(RedisError, OSError):
                await self._run_lua(
                    redis_client,
                    "touch",
                    SEMANTIC_TOUCH_LUA,
                    [self.lru_key],
                    [doc_id],
                )

        return SemanticLookupResult(
            hit=parsed,
            similarity=similarity,
            query_vector=vec_bytes,
        )

    async def store(
        self,
        redis_client: Redis | None,
        *,
        namespace: str,
        model_alias: str,
        context_hash: str,
        params_hash: str = "",
        last_user_text: str,
        response: dict[str, Any],
        query_vector: bytes | None = None,
    ) -> bool:
        """Persist an eligible completion response and its embedding in Redis Stack with LRU."""
        if not self.enabled or not is_response_cacheable(response):
            return False
        if (
            redis_client is None
            or not callable(getattr(redis_client, "ft", None))
            or self.redis_backoff.should_skip()
        ):
            return False

        serialized = json.dumps(response, separators=(",", ":"), ensure_ascii=False)
        if len(serialized.encode("utf-8")) > self.max_entry_bytes:
            return False

        vec_bytes = (
            query_vector
            if query_vector is not None
            else await self._embed_with_backoff(last_user_text)
        )
        if vec_bytes is None:
            return False

        key = self.entry_key(
            namespace=namespace,
            model_alias=model_alias,
            context_hash=context_hash,
            params_hash=params_hash,
            last_user_text=last_user_text,
        )
        guard_features_json = json.dumps(
            extract_risk_features(last_user_text).to_dict(),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        try:
            await self._run_lua(
                redis_client,
                "store",
                SEMANTIC_STORE_LUA,
                [key, self.lru_key],
                [
                    self.ttl_seconds,
                    self.max_entries,
                    namespace,
                    context_hash,
                    model_alias,
                    params_hash,
                    vec_bytes,
                    serialized,
                    str(int(time.time())),
                    guard_features_json,
                ],
            )
            self.redis_backoff.record_success()
            return True
        except (RedisError, OSError) as exc:
            self.redis_backoff.record_failure()
            logger.warning("semantic_store_failed_open", error=str(exc))
            return False
