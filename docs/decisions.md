# Architecture & Design Decisions Log

Short, dated engineering notes capturing key trade-offs, deferred work, and known limitations.

---

## 2026-12-01 — PostgreSQL 16 and Redis Stack for state and vector caching (S01)

- **Context:** The gateway needs durable storage for API keys and request logs, plus low-latency shared state for rate-limiting counters, auth caching, circuit breakers, and semantic vector search.
- **Decision:** Use **PostgreSQL 16** (async SQLAlchemy 2 + `asyncpg` + Alembic) as the primary relational database and **Redis Stack** (`redis/redis-stack-server`) for auth caching, Lua token buckets, circuit breaker state, and the semantic HNSW cache index.
- **Trade-off / Rationale:** Keeps the infrastructure footprint to two standard containers (`postgres` and `redis`) instead of introducing a separate vector database (Qdrant/Chroma) alongside Redis.

## 2026-12-01 — PostgreSQL mapped to host port 5433 in Docker Compose (S01)

- **Context:** Developer machines frequently already run a local PostgreSQL instance on the default port `5432`.
- **Decision:** Expose Postgres on host port `5433` (`5433:5432` in `docker-compose.yml` and `.github/workflows/ci.yml`) while keeping container-to-container traffic on internal port `5432`.
- **Trade-off / Rationale:** Avoids port collisions on developer workstations without changing internal Docker networking (`postgres:5432`). Host-side tools (`alembic`, `pytest`, local scripts) connect via `localhost:5433`.

## 2026-12-03 — Upstream error mapping policy (S05)

- **Context:** Upstream providers return varied HTTP error codes (`400`, `401`, `403`, `404`, `413`, `422`, `429`, `5xx`) and transport/timeout failures, and upstream `401`/`403` bodies may echo provider credentials or account hints.
- **Decision:** In `app/api/chat.py` (`_map_provider_error`) and `app/providers/openai_compat.py`:
  - `400`, `404`, `413`, `422` from upstream map to client `400 BadRequestError` (caller-fixable request errors).
  - `401` and `403` from upstream map to `502 UpstreamError` (`code="upstream_auth_error"`) with a generic message so upstream provider credentials/details are never leaked to gateway clients.
  - `429`, `5xx`, invalid upstream JSON, and network errors map to `502 UpstreamError`.
  - Upstream timeouts map to `504 GatewayTimeoutError`.
- **Trade-off / Rationale:** Preserves clean client-vs-gateway fault boundaries and prevents secret/account leakage while keeping all responses in the OpenAI error envelope.

## 2026-12-04 — Streaming token estimation with tiktoken and `include_usage` injection deferred to S12 (S06)

- **Context:** OpenAI-compatible streaming endpoints omit the final `usage` chunk unless the client sends `stream_options: {"include_usage": true}` (and some providers ignore it or omit usage entirely).
- **Decision:** For Week 1 (S06), forward client payloads unchanged without injecting `stream_options.include_usage`. When an upstream stream omits usage, estimate prompt and completion tokens via `tiktoken` (`cl100k_base`, with a `~4 chars/token` offline fallback in `app/core/tokens.py`) and flag `tokens_estimated=True` in `StreamUsage`.
- **Deferred Work:** Automatic `stream_options.include_usage` injection (when safe for the target provider) and persisting `tokens_estimated` into `request_logs` are deferred to S12 (usage & cost accounting).

## 2026-12-04 — Client disconnect before first upstream response byte (S06)

- **Context:** In `app/api/chat.py`, `provider.stream_chat_completion(...)` awaits the upstream response headers before returning a `StreamingResponse` whose generator polls `request.is_disconnected()` inside `stream_upstream_sse`.
- **Known Limitation:** If the client disconnects *after* sending the request but *before* the upstream provider sends its initial response status/headers, the gateway does not cancel the pending upstream `client.stream(...).__aenter__()` call until the provider responds or times out; once streaming begins, disconnects cancel and close the upstream stream promptly.
- **Future Mitigation:** Wrap pre-header upstream initiation with a disconnect-watcher task if slow pre-TTFB cancellation becomes critical.

## 2026-12-04 — Running `alembic upgrade head` at container startup (S07)

- **Context:** `docker-compose.yml` starts the gateway with `sh -c "alembic upgrade head && uvicorn app.main:app ..."`.
- **Decision:** Acceptable for single-instance local development and v1 single-node deployment.
- **Trade-off / Limitation:** Running `alembic upgrade head` inside the application entrypoint will race if multiple gateway replicas boot concurrently against the same Postgres database. Multi-replica deployments must move migrations to a dedicated pre-deploy job or init container before starting app replicas.

## 2026-12-04 — Week 1 baseline vs spec targets (S09)

- **Context:** `docs/PROJECT_SPEC.md` section 7 sets initial Week 1 targets (`<= 5 ms` p50 and `<= 15 ms` p95 non-streaming overhead, `<= 20 ms` p95 streaming TTFB/TTFC overhead, `>= 300 req/s` throughput on a 2 vCPU / 4 GB machine) and states that targets are validated on Linux and revisited with evidence rather than changed silently.
- **Measured Numbers (Windows 11 + Docker Desktop/WSL2, single Uvicorn worker, 60 s warmup, 3 runs each):**
  - `c=20, 10s x 3` (`bench/results/week1_baseline.json`): non-streaming direct `50.010 ms` p50 / `77.065 ms` p95 (`368.73 req/s`), gateway `77.177 ms` p50 / `211.668 ms` p95 (`225.36 req/s`), overhead **`27.168 ms` p50 / `134.603 ms` p95**; streaming TTFC direct `54.105 ms` p50 / `166.023 ms` p95 (`279.17 req/s`), gateway `72.735 ms` p50 / `146.156 ms` p95 (`81.98 req/s`), overhead **`18.558 ms` p50** and p95 **`not meaningful (measurement noise)`** (gateway p95 < direct p95).
  - `c=20, 30s x 3` (`bench/results/week1_baseline_30s.json`): non-streaming overhead **`20.214 ms` p50 / `95.604 ms` p95** (`271.20 req/s` gateway vs `411.44 req/s` direct); streaming TTFC overhead **`20.219 ms` p50 / `66.089 ms` p95** (`92.27 req/s` gateway vs `359.78 req/s` direct).
  - `c=5, 10s x 3` (`bench/results/week1_baseline_c5.json`): non-streaming overhead **`3.997 ms` p50 / `5.033 ms` p95** (`103.40 req/s` gateway vs `113.46 req/s` direct); streaming TTFC overhead **`3.345 ms` p50 / `4.074 ms` p95** (`73.30 req/s` gateway vs `107.38 req/s` direct).
- **Decision:** Keep the spec targets in `docs/PROJECT_SPEC.md` **as-is** until re-measured on a Linux host (the deployment VM) in Week 6. The targets in the spec are validated only on Linux 2 vCPU, and the Windows Docker Desktop/WSL2 baseline misses them at `concurrency=20` due to shared-laptop load generation, WSL2 port-forwarding/virtualization overhead, and single-worker Uvicorn saturation (whereas at `concurrency=5` per-request overhead drops to `3.997 ms` p50 / `5.033 ms` p95).

## 2026-12-04 — Per-key RPM rate limiting: Redis `TIME`, fail-open, and unlimited convention (S10)

- **Context:** Multiple gateway replicas or concurrent requests must enforce per-key requests-per-minute limits atomically without clock drift or stale Redis keys, and the gateway must behave predictably if Redis is temporarily unreachable or a key has no RPM cap.
- **Decisions:**
  - **Atomic Lua script with Redis `TIME` and `120 s` TTL:** `app/pipeline/ratelimit.py` executes a single Lua script (`RPM_TOKEN_BUCKET_LUA`) using the Redis server clock (`TIME`) so all replicas share one clock, and sets `EXPIRE key 120` (2× the 60 s refill window) so idle buckets expire automatically without losing active state.
  - **Fail-open when Redis is unavailable (with 5 s short-circuit backoff):** On `RedisError` or `OSError` (with `1 s` connect/read timeouts on the Redis client), the gateway allows the request (`allowed=True`), logs a structured warning (`rate_limit_redis_unavailable_fail_open`), increments `rate_limit_fail_open_counter`, and activates an in-process `RedisBackoff` (`REDIS_FAIL_BACKOFF_SECONDS`, default `5.0 s`) shared between the rate limiter and the auth cache lookup so subsequent requests skip Redis immediately instead of paying a 1 s connection timeout on every request until the window expires. *Reasoning:* Auth (Postgres fallback) and upstream proxying still function when Redis restarts or blips; failing closed or paying per-request timeouts would degrade or break all client traffic, whereas failing open with short-circuit backoff preserves availability and latency while alerting operators via logs and metrics (exposed in S13).
  - **Unlimited key convention:** `rpm_limit == 0` (or `None` in code) means **unlimited**; `POST /admin/keys` and `PATCH /admin/keys/{id}` accept `rpm_limit >= 0` (`0` skips the Redis bucket and omits numeric `X-RateLimit-*` headers).
  - **Headers:** Every positive-limit `200` and `429` response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Remaining-Requests`, and `X-RateLimit-Reset` (Unix epoch seconds from Redis `TIME`); `429` responses also include `Retry-After` (integer seconds ≥ 1 computed from the token deficit and refill rate).
  - **Known gap — invalid-key floods:** Authentication runs before per-key rate limiting (per spec section 5), so unauthenticated or invalid-key floods hit the auth path (and Postgres on cache miss) without rate limiting. Per-IP / auth-endpoint rate limiting is not implemented yet and will be handled later.
  - **Pre-route vs route rejections:** `400`/`413` body parsing errors reject before the rate limiter and consume no tokens; `400 model_not_found` rejections occur during route resolution after the limiter (per spec section 5) and still consume one RPM token (reserved TPM tokens are refunded in full).

## 2026-12-04 — Atomic RPM + TPM admission reservation and shielded streaming refund (S11)

- **Context:** Checking RPM and TPM in separate Redis calls risks leaving an RPM token consumed if TPM rejects, and streaming disconnects cancel the response task before post-stream cleanup if not shielded.
- **Decisions:**
  - **Combined atomic admission Lua script (`ADMIT_RPM_TPM_LUA`):** Checks both `gw:rl:{key_id}:rpm` and `gw:rl:{key_id}:tpm` in one Redis Lua call and deducts from neither bucket unless both have sufficient capacity.
  - **Reservation & refund (`TPM_REFUND_LUA`):** Reserves `tiktoken` prompt estimate + `max_tokens` (falling back to `DEFAULT_MAX_TOKENS=1024`) at admission, then reconciles `reserved - actual` in a second Lua script after non-streaming completion, pre-upstream failure (`actual=0`), or inside a `anyio.CancelScope(shield=True)` `finally` block for SSE streams (covering normal completion, mid-stream error, and client disconnect).
  - **Approximate by design & no extra charge:** The TPM limiter uses `tiktoken` (`cl100k_base`) as an approximation for non-OpenAI models and applies **no extra charge if actual usage exceeds the reservation** (`refund_tpm` skips when `actual >= reserved`). This avoids negative-balance edge cases and secondary debit round-trips for minor tokenizer variance while still bounding burst throughput within a small margin.
  - **Large `max_tokens` reservations:** Requesting a large `max_tokens` (or omitting it and hitting `DEFAULT_MAX_TOKENS=1024`) temporarily holds that full share of the TPM bucket until the response finishes and the unused portion is refunded.
  - **Unlimited convention:** `tpm_limit == 0` (or `None` in code) means unlimited TPM, matching `rpm_limit == 0`.

## 2026-12-04 — Async request log queue drop policy, `include_usage` injection, and virtual pricing (S12)

- **Context:** Writing Postgres `request_logs` synchronously on the request path would add database latency to every completion; additionally, clients often omit `stream_options.include_usage` on streaming calls.
- **Decisions:**
  - **Bounded log queue with drop-newest backpressure & bounded write retries:** `RequestLogWriter` buffers entries in an `asyncio.Queue(maxsize=10000)` (`LOG_QUEUE_MAXSIZE`) and writes batches asynchronously in a background task, flushing all queued entries on `lifespan` shutdown. When the queue is full, **`enqueue()` drops the newest incoming entry** (`put_nowait` catches `QueueFull`), increments `dropped_logs_counter`, and logs a warning without blocking requests. When Postgres is unavailable during a batch flush, the worker retries up to `3` times with exponential backoff (`0.1s`, `0.2s`, `0.4s`), then drops that batch, increments `failed_log_writes_counter`, and continues draining subsequent batches without crashing. *Reasoning:* Dropping newest is O(1) and race-free on `asyncio.Queue`, preserves earlier admitted telemetry during overload, and ensures DB stalls never degrade request latency.
  - **Conditional `stream_options.include_usage` injection & stripping:** Per-provider `supports_stream_usage` in `config/models.yaml` (`mock: true`, `openai: true`, `groq`/others: `false`). When a client omits `include_usage` on a supporting provider, the gateway injects `stream_options.include_usage = true` upstream to record exact tokens (`tokens_estimated=false`), then strips the extra usage-only SSE frame before delivering bytes to the client; when the client explicitly requested usage (or the provider does not support it), raw bytes pass through untouched.
  - **Virtual reference prices in `config/pricing.yaml`:** `mock-small` and `mock-large` (and free-tier dev models) carry `is_virtual: true` reference prices with source URL, date, and `verified` / `verified_on` metadata (currently marked `verified: false` until live-checked against provider pricing pages), stored in `Numeric(16, 10)` to prevent rounding loss on small token counts. No prompt or response text is stored (`LOG_PROMPTS=false`).
  - **No foreign key on `request_logs.api_key_id`:** Soft-revoke (`is_active=false`) means `api_keys` rows are not deleted in production; the FK was omitted intentionally to keep telemetry logging independent of the auth table and for test isolation (so tests can override `require_api_key` without seeding `api_keys`). *Trade-off:* Postgres does not enforce referential integrity on `request_logs.api_key_id`.

## 2026-12-04 — Prometheus `/metrics` access control and bounded label cardinality (S13)

- **Context:** Exposing `/metrics` unauthenticated on the public internet can leak traffic volumes, model mix, error rates, and cost trends; meanwhile, unbounded labels (like `api_key_id` or raw requested `model`) cause Prometheus series explosions.
- **Decisions:**
  - **Protected by `ADMIN_TOKEN` by default (`METRICS_PUBLIC=false`):** `GET /metrics` requires `Authorization: Bearer <ADMIN_TOKEN>` unless `METRICS_PUBLIC=true` is explicitly set when running behind a private/internal network scraper.
  - **Strict label allow-lists:** `model` records only configured alias names from `config/models.yaml` (mapping any unknown requested string to `"unknown"`), `provider` maps to configured providers / `"none"` / `"unknown"`, and `status`, `cache`, `direction`, `reason`, and error `type` use bounded enumerations. API key IDs, request IDs, and prompt text never appear in metric labels.
  - **Per-app `CollectorRegistry` & resilience counters:** `GatewayMetrics` isolates metrics per `FastAPI` instance to keep tests clean, wraps all metric calls in `_safe_record` so telemetry errors are logged and never turn requests into 500s, and wires `gw_log_dropped_total`, `gw_log_write_failed_total`, and `gw_rate_limit_fail_open_total` directly to the async log writer and rate limiter counters.
  - **How `gw_overhead_seconds` is measured (and why it differs from S09):**
    - *Non-streaming:* `max(0.0, total_s - upstream_elapsed)` where `total_s` is wall-clock time inside `chat_completions` (JSON body parsing/validation, rate-limit admission, routing, post-completion TPM refund, virtual cost computation, metric recording, and log enqueuing) and `upstream_elapsed` is the awaited `provider.chat_completion(...)` duration. It excludes auth dependency time before `chat_completions` and HTTP response serialization/socket I/O.
    - *Streaming:* `pre_stream_overhead_s = stream_call_start - req_start`, measuring in-handler work before `await provider.stream_chat_completion(...)` is invoked (it does not include per-chunk SSE forwarding overhead during the stream).
    - Because of those boundaries (and no Docker/WSL2 client-loopback TCP hop), `gw_overhead_seconds` is **not directly comparable** to the S09 gateway-minus-direct benchmark figures.

## 2026-12-04 — Exact-match cache design, parameters, eviction, rate-limit treatment, and privacy (S14)

- **Context:** Repeated deterministic prompts can be served directly from Redis without hitting upstream LLM providers, while preserving per-key tenant isolation, quota enforcement, and bounded Redis memory.
- **Decisions:**
  - **Full request-body key hashing & explicit ignore list:** `build_exact_cache_hash` hashes `(cache_namespace, model_alias, normalized_messages, remaining_body_params)` with SHA-256 over the full parsed JSON request body, omitting only an explicit ignore list (`model`, `messages`, `stream`, `stream_options`, `user` — fields that cannot affect model output or are hashed separately). Unknown and vendor-specific fields are included so they can only cause cache misses, never wrong hits. Streaming and non-streaming requests share one `chat.completion` JSON entry, replayed as SSE chunks when `stream=true`.
  - **Keyed by model alias, not resolved upstream model:** Cache keys hash the requested `model` alias (e.g., `"fast"`, `"auto"`) rather than the resolved `(provider, model)` candidate. This avoids pre-routing ambiguity for rule-routed aliases and keeps lookup independent of fallback selection; updating an alias's candidate in `config/models.yaml` waits for `CACHE_TTL_SECONDS` or a cache flush.
  - **Eligibility & max entry size (`temperature` omitted = `1.0`):** Per spec FR-5.4, requests are eligible only when `temperature <= CACHE_MAX_TEMPERATURE` (`0.3`; omitted `temperature` defaults to `1.0` -> `BYPASS`), no `tools`/`tool_choice`/`functions` are present, and `X-GW-Cache` is neither `bypass` nor `no-store`. Only `200` responses with `finish_reason` in `{"stop", "length"}` whose serialized UTF-8 size fits within `CACHE_MAX_ENTRY_BYTES` (`524288` bytes) are stored (never errors, partial/disconnected streams, or oversized payloads).
  - **Atomic ZSET LRU index, TTL expiry cleanup, and concurrent writes (`gw:cache:exact:lru`):** Rather than relying on Redis global `allkeys-lru` (which would also evict rate-limit buckets, auth cache, and circuit breaker keys), we maintain an explicit sorted set `gw:cache:exact:lru` scored by Redis `TIME` milliseconds:
    - *TTL cleanup from the LRU sorted set:* If a key is queried after its Redis `EX` TTL expires, `CACHE_GET_LUA` sees `GET == nil` and removes its member with `ZREM`. For expired keys that are never queried again, `CACHE_SET_LUA` runs `ZREMRANGEBYSCORE KEYS[2] "-inf" (now_ms - ttl * 1000 - 1)` before inserting so expired members are purged from `gw:cache:exact:lru` automatically on subsequent writes.
    - *Atomicity under concurrent writes:* Redis executes `CACHE_SET_LUA` as one non-preemptible transaction (`ZREMRANGEBYSCORE`, `SET ... EX ttl`, `ZADD`, `ZCARD > max_entries`, `ZPOPMIN`, `DEL`), guaranteeing `ZCARD` and live key count stay atomically `<= CACHE_MAX_ENTRIES` (`10000`) under parallel writers.
  - **Hit headers & replayed response metadata (`id`, `created`, `usage`):** Cache hits return `X-GW-Cache: HIT-EXACT` and `X-GW-Provider: cache` on both non-streaming JSON responses and replayed SSE streaming responses. Stored responses return the original completion `id`, `created` timestamp, and `usage` object verbatim (while gateway `request_logs` record `cost_usd=0` and the TPM limiter refunds 100%).
  - **Concurrent identical misses are not coalesced (known limitation):** Cold cache misses do not use single-flight locking or request coalescing; N concurrent identical requests hitting a cold cache all return `MISS` and call upstream concurrently, and subsequent requests return `HIT-EXACT`.
  - **Rate limiting and logging on cache hits:** A cache hit still consumes **1 RPM** request token (protecting gateway request capacity), refunds **100% of reserved TPM** tokens (`actual_tokens=0`, because zero upstream provider tokens were spent), and writes a `request_logs` row with `cache_status="HIT-EXACT"` and `cost_usd=0`.
  - **Fail-open on Redis outages:** `ExactCache` shares `app.state.redis_backoff` (`5 s` short-circuit) so Redis outages immediately fall back to upstream providers (`X-GW-Cache: MISS`).
  - **Benchmark / workload note (`temperature=0`):** Because omitting `temperature` defaults to `1.0` (`BYPASS`), benchmarks or replay workloads measuring exact caching **must set `temperature: 0`** (or `<= CACHE_MAX_TEMPERATURE`) explicitly.
  - **Privacy consideration:** Cache keys are SHA-256 hashes (request messages are never stored in plaintext in keys or logs), **but cached values in Redis store the full completion response text** so hits can be replayed. Operators should treat Redis data as sensitive and use `X-GW-Cache: no-store` / `bypass` (and per-key `cache_namespace` isolation) for sensitive workloads.
