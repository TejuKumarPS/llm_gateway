# LLM Gateway: Project Documentation

Version 1.0 · 26 November 2026 · Audience: the developer(s) building the project · Status: ready to build

## 1. Purpose of this document

This document describes what to build, why, and how. It covers the product goals, functional and non-functional requirements, API contract, data model, design decisions, the tech stack with alternatives and reasons, testing and benchmarking, and the delivery plan. A developer should be able to start building from this document alone. Where a decision was still open, a default has been chosen (see section 15) so work is never blocked.

## 2. Project overview

**What it is:** an LLM gateway. It is a service that sits between applications and LLM providers (OpenAI-compatible APIs, Groq, Gemini, local Ollama and so on). Applications change one base URL and send the same requests as before. The gateway then adds cost savings (caching, routing), safety (authentication, rate limiting) and reliability (timeouts, retries, fallbacks, circuit breakers), and records usage, cost and latency.

**Why it exists:** teams that call LLM APIs directly overspend on repeated questions, have no control over who uses how much, and go down when a provider fails. Gateways such as LiteLLM, Portkey and Helicone exist, and many companies build one internally. This project is a focused implementation whose value is **measured results**, not feature count.

**Project owner’s goals:**

- Produce a portfolio-grade backend project with measurable, reproducible results (cost reduction, cache quality, latency overhead, throughput, resilience).
- Demonstrate backend engineering depth in an AI context: streaming, caching trade-offs, rate limiting, failure handling, observability.

**Non-goals:**

- Not a commercial product. No billing, no multi-organisation tenancy, no end-user UI beyond dashboards.
- Not a model host and not a fine-tuning or training system.
- Not trying to match every feature of LiteLLM or Portkey.

**Success criteria** (final numbers are reported honestly; targets are initial and revisited after the Week 1 baseline):

- Works with the official OpenAI Python SDK by changing only `base_url` and API key.
- LLM spend cut by at least 30% on the defined replay workload using caching and routing.
- Wrong semantic-cache-hit rate of at most 3% on a hand-checked sample.
- Gateway latency overhead of p95 ≤ 15 ms (cache bypass, non-semantic path) against a zero-latency mock provider.
- Sustains at least 300 requests/second on a 2 vCPU / 4 GB machine without errors (stretch: 500).
- At least 99% of requests still served when the primary provider is failing 30% of the time.

## 3. Users and use cases

- **Application developer (primary):** points an app at the gateway, gets an API key, expects identical behaviour to the upstream provider plus lower cost.
- **Platform admin (the project owner):** creates and revokes keys, sets limits, watches cost, latency and cache dashboards, tunes cache threshold and routing.
- **Reviewer or recruiter (indirect):** reads the README and case study, opens the live demo, checks the benchmark methodology.

Key use cases: (1) call chat completions through the gateway, streaming or not; (2) get a cached answer for a repeated or paraphrased question; (3) be rate limited fairly when over quota; (4) keep working when a provider is slow or down; (5) route easy prompts to a cheap model and hard ones to a stronger model; (6) review cost and latency per key and per model.

## 4. Scope

**In scope (v1):**

- `POST /v1/chat/completions` (streaming and non-streaming), `GET /v1/models`.
- API key authentication and admin key management.
- Per-key rate limiting (requests/minute and tokens/minute) and optional daily budget.
- Exact-match and semantic caching.
- Timeouts, retries with backoff, fallback chains, circuit breakers.
- Rule-based model routing.
- Request logging, cost and token accounting, Prometheus metrics, Grafana dashboards.
- Mock LLM server, replay and load-test tooling, benchmark report.
- Dockerised deployment with a live demo.

**Out of scope (v1):** embeddings, image, audio and legacy completions endpoints; fine-tuning; custom web UI; SSO; billing; response guardrails or content moderation; multi-region deployment. Tool or function-calling requests are **passed through unchanged and never cached**.

## 5. System architecture

**Components:**

- **Gateway service (FastAPI):** the request pipeline described below.
- **Redis Stack:** rate limit counters, exact and semantic cache (vector index), circuit breaker state, cached key lookups.
- **Postgres:** API keys, request logs, usage aggregates.
- **Provider adapters:** one interface, implementations for the mock provider and any OpenAI-compatible provider.
- **Embedding worker (in-process):** local sentence-transformers model, run in a thread pool so it never blocks the event loop.
- **Mock LLM server:** separate FastAPI service with configurable latency, error rate and token output.
- **Prometheus + Grafana:** metrics and dashboards.
- **Load and replay tools:** k6 for load, a Python replay script for cost and cache experiments.

**Request lifecycle (the contract every request follows):**

1. Receive request, assign a request ID (`X-Request-Id`), start timers.
2. Authenticate the API key (SHA-256 hash lookup, cached in Redis for 60 s). Reject with 401 if invalid or inactive.
3. Validate the body with Pydantic. Reject bodies over 1 MB with 413.
4. Check rate limits (requests and tokens) and daily budget. Reject with 429 and `Retry-After` if exceeded.
5. Resolve the route: map the requested model alias to an ordered list of candidate (provider, model) pairs using the router.
6. If eligible, look up the cache: exact match first, then semantic. On a hit, return it (replayed as an SSE stream if the client asked for streaming).
7. On a miss, send the request to the first candidate whose circuit is not open, applying timeouts and retries. On failure, move to the next candidate.
8. Return the response. When streaming, forward chunks immediately while buffering a copy for cache write and token counting.
9. After the response: write the cache entry (if eligible), reconcile the token bucket with actual usage, enqueue the log record, update metrics.

## 6. Functional requirements

Priority: **M** = must, **S** = should, **C** = could.

**FR-1 API compatibility**

- FR-1.1 (M) `POST /v1/chat/completions` accepts the OpenAI chat completion request schema and returns the OpenAI response schema, including usage fields.
- FR-1.2 (M) Unknown request fields are passed through to the provider unchanged.
- FR-1.3 (M) `GET /v1/models` lists the configured model aliases.
- FR-1.4 (M) Errors use the OpenAI-style error object (see section 8).
- FR-1.5 (M) The official OpenAI Python SDK works with only `base_url` and `api_key` changed (automated contract test).

**FR-2 Streaming**

- FR-2.1 (M) When `stream: true`, return Server-Sent Events in the OpenAI chunk format, ending with `data: [DONE]`.
- FR-2.2 (M) Chunks are forwarded as they arrive; the gateway must not wait for the full response.
- FR-2.3 (M) Token usage for streamed responses is captured from the final usage chunk when the provider sends it, otherwise estimated with a tokenizer and flagged as `estimated` in logs.
- FR-2.4 (M) Client disconnects cancel the upstream request.
- FR-2.5 (S) Cache hits are replayed as an SSE stream with small, configurable inter-chunk delay (default 0).

**FR-3 Authentication and key management**

- FR-3.1 (M) Clients authenticate with `Authorization: Bearer <key>`.
- FR-3.2 (M) Keys are random, high-entropy, prefixed `gw_live_`; only the SHA-256 hash and a short prefix are stored. The full key is shown once at creation.
- FR-3.3 (M) Admin endpoints (section 8) create, list, update limits for, and revoke keys, protected by an `ADMIN_TOKEN`.
- FR-3.4 (M) Provider API keys are read from environment variables or a secrets file and never logged or returned.

**FR-4 Rate limiting and budgets**

- FR-4.1 (M) Per-key requests-per-minute (RPM) and tokens-per-minute (TPM) limits, enforced with a token bucket in Redis.
- FR-4.2 (M) The check is atomic (Lua script) so concurrent requests cannot overshoot.
- FR-4.3 (M) Input tokens plus `max_tokens` (or a default) are reserved at admission; the difference to actual usage is refunded after completion.
- FR-4.4 (M) A limited request receives 429 with `Retry-After` and `X-RateLimit-*` headers.
- FR-4.5 (S) Optional per-key daily budget in USD; over-budget requests receive 429 with code `budget_exceeded`.

**FR-5 Caching**

- FR-5.1 (M) **Exact cache:** key is a hash of (namespace, model alias, normalised messages, relevant sampling parameters). Hit returns the stored response.
- FR-5.2 (M) **Semantic cache:** embed the last user message; search for the nearest stored entry within the same namespace and the same context hash (system prompt plus earlier turns, hashed); accept a hit only if cosine similarity ≥ the configured threshold (default 0.92, tuned in Week 3).
- FR-5.3 (M) **Isolation:** cache entries are namespaced per API key by default, so one client can never receive another client’s cached answers. A shared namespace is an explicit, per-key opt-in.
- FR-5.4 (M) **Eligibility:** only cache when `temperature` ≤ 0.3 (configurable), no `tools`, the response finished normally, and the client has not sent `X-GW-Cache: bypass` or `no-store`.
- FR-5.5 (M) TTL per entry (default 24 h) and a maximum entry count with eviction (LRU).
- FR-5.6 (M) Every response carries `X-GW-Cache: HIT-EXACT | HIT-SEMANTIC | MISS | BYPASS`.
- FR-5.7 (S) Record similarity score on semantic hits in logs so thresholds can be analysed.

**FR-6 Reliability**

- FR-6.1 (M) Timeouts: connect 3 s, time-to-first-token 15 s, total 60 s (all configurable).
- FR-6.2 (M) Retries: up to 2 retries with exponential backoff and jitter on timeouts, 429 and 5xx. **Never retry once any bytes have been streamed to the client.**
- FR-6.3 (M) Fallback: if a candidate fails after retries, try the next candidate in the alias chain.
- FR-6.4 (M) Circuit breaker per (provider, model): opens after 5 consecutive failures or ≥ 50% failures over the last 20 requests; stays open for 30 s; then half-open allows one probe request.
- FR-6.5 (M) If every candidate fails or is open, return 502 (all failed) or 503 (all circuits open) with an OpenAI-style error.
- FR-6.6 (S) Responses report which provider served them via `X-GW-Provider` and `X-GW-Model`.

**FR-7 Routing**

- FR-7.1 (M) Model aliases are defined in `config/models.yaml`, each mapping to an ordered candidate list.
- FR-7.2 (S) Alias `auto` routes by rules: prompt token count, presence of code or maths keywords, and conversation length. Short or simple prompts go to the cheap tier; others to the strong tier.
- FR-7.3 (S) Clients may override with `X-GW-Route: <alias>`.
- FR-7.4 (S) The routing decision and reason are stored in the log (`route_reason`).

**FR-8 Observability, usage and cost**

- FR-8.1 (M) Every request produces one log row (section 9) written asynchronously, so logging never adds user-facing latency.
- FR-8.2 (M) Cost is computed from tokens and a price table in `config/pricing.yaml` (price per million input and output tokens per model, with source URL and date). Where free tiers or the mock are used, cost is a **virtual cost at published list prices** so savings can still be measured.
- FR-8.3 (M) Prometheus metrics at `/metrics` (section 10).
- FR-8.4 (M) Grafana dashboard: requests/s, cache hit ratio, p50/p95 latency, cost over time, errors by type, circuit state per provider.
- FR-8.5 (M) Prompt and response text is **not** logged by default (`LOG_PROMPTS=false`).

**FR-9 Operations**

- FR-9.1 (M) `GET /healthz` (process alive) and `GET /readyz` (Redis and Postgres reachable).
- FR-9.2 (M) `docker compose up` starts the full stack locally, including mock server, Prometheus and Grafana.
- FR-9.3 (S) Admin endpoints for cache stats and cache flush.

## 7. Non-functional requirements

- **Performance:** overhead p50 ≤ 5 ms and p95 ≤ 15 ms for cache-bypass requests against a zero-latency mock; time-to-first-byte overhead on streams ≤ 20 ms p95; exact-cache hits ≤ 10 ms p95 end to end; semantic lookup latency (embedding plus vector search) reported separately and expected ≤ 60 ms p95 on CPU. Throughput target 300 req/s (stretch 500) on 2 vCPU / 4 GB. Targets are validated after Week 1; if unachievable they are changed in this document with evidence, not silently.
- **Reliability:** no single provider failure causes a client-visible outage while a fallback exists; no data loss for log rows under normal shutdown (flush queue on SIGTERM).
- **Scalability:** the gateway is stateless; all shared state lives in Redis and Postgres, so multiple replicas behind a load balancer are possible without code changes (v1 deploys one node).
- **Security:** TLS terminated at a reverse proxy in deployment; keys stored hashed; secrets only via environment or secrets file; per-key cache isolation; 1 MB body limit; no prompt text in logs by default; admin endpoints separate from client auth.
- **Maintainability:** Python type hints throughout; `ruff` lint clean; at least 80% test coverage on core modules (rate limiter, cache, circuit breaker, router, streaming); provider logic only behind the adapter interface.
- **Portability:** runs anywhere Docker runs; no cloud-vendor-specific services.
- **Compatibility:** OpenAI chat completions schema compatibility, verified by the contract test using the official SDK.
- **Observability:** every request traceable via request ID across logs, metrics and response headers.
- **Cost:** development and testing must be possible at near-zero spend using the mock server, Ollama and free provider tiers (verify current free-tier limits before relying on them).

## 8. API specification

**Client endpoints** (auth: `Authorization: Bearer gw_live_...`)

`POST /v1/chat/completions` request example:

```json
{
  "model": "auto",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "How do I reset my password?"}
  ],
  "temperature": 0,
  "max_tokens": 300,
  "stream": false
}
```

Response: standard OpenAI chat completion object. Response headers added by the gateway:

- `X-Request-Id`
- `X-GW-Cache` (HIT-EXACT, HIT-SEMANTIC, MISS, BYPASS)
- `X-GW-Provider`, `X-GW-Model`
- `X-GW-Route-Reason` (for example `auto:short_prompt`)
- `X-RateLimit-Remaining-Requests`, `X-RateLimit-Remaining-Tokens`
- `Retry-After` (on 429 and 503)

Optional request headers: `X-GW-Cache: bypass | no-store`, `X-GW-Route: <alias>`, `X-GW-Fallback: off`.

`GET /v1/models` returns the list of aliases in the OpenAI list format.

**Error format** (all errors):

```json
{"error": {"message": "Rate limit exceeded", "type": "rate_limit_error", "code": "rate_limit_exceeded", "param": null}}
```

Status codes: 400 invalid request, 401 missing or invalid key, 403 key disabled, 413 body too large, 429 rate limit or budget exceeded, 502 all providers failed, 503 all circuits open, 504 total timeout reached.

**Admin endpoints** (auth: `Authorization: Bearer <ADMIN_TOKEN>`)

- `POST /admin/keys` create a key (name, rpm\_limit, tpm\_limit, daily\_budget\_usd); returns the full key once.
- `GET /admin/keys` list keys (prefix only).
- `PATCH /admin/keys/{id}` change limits or deactivate.
- `DELETE /admin/keys/{id}` revoke.
- `GET /admin/usage?key_id=&from=&to=` aggregated tokens, cost, requests, cache hit ratio.
- `GET /admin/cache/stats`, `POST /admin/cache/flush`.

**Operational:** `GET /healthz`, `GET /readyz`, `GET /metrics`.

## 9. Data model

**Postgres**

- `api_keys`: id (uuid), name, key\_hash (unique), key\_prefix, rpm\_limit, tpm\_limit, daily\_budget\_usd (nullable), cache\_namespace, is\_active, created\_at, last\_used\_at.
- `request_logs`: id (uuid, equals request ID), ts, api\_key\_id, requested\_model, resolved\_provider, resolved\_model, route\_reason, cache\_status, similarity\_score (nullable), status\_code, stream (bool), prompt\_tokens, completion\_tokens, tokens\_estimated (bool), cost\_usd, latency\_ms, ttfb\_ms, retries, fallback\_used (bool), error\_type (nullable).
- Indexes: `request_logs(ts)`, `request_logs(api_key_id, ts)`.
- Migrations via Alembic.

**Redis** (key naming is prefixed `gw:`)

- `gw:rl:{key_id}:rpm` and `gw:rl:{key_id}:tpm`: token bucket state.
- `gw:auth:{key_hash}`: cached key record, TTL 60 s.
- `gw:cache:exact:{hash}`: stored response, TTL per config.
- `gw:cache:sem:{id}`: hash with namespace, context\_hash, embedding (float32 bytes), response JSON, model alias, created\_at; indexed by a vector index (HNSW, cosine) filtered by namespace.
- `gw:cb:{provider}:{model}`: circuit breaker state and counters.

## 10. Detailed design notes

**Rate limiting.** A Lua script atomically refills the bucket from elapsed time, checks capacity, and deducts. Two buckets per key (requests, tokens). Tokens are reserved at admission (input tokens counted with `tiktoken` as an approximation for non-OpenAI models, plus `max_tokens`) and the unused part is refunded afterwards.

**Semantic cache correctness.** The biggest risk in this project is returning a confidently wrong cached answer. Mitigations are built in: high default threshold; hit allowed only when system prompt and earlier turns hash identically; only low-temperature requests; per-key namespaces; similarity stored for audit. The Week 3 experiment sweeps thresholds (for example 0.80 to 0.98), and for each records hit rate and the wrong-hit rate on a hand-checked sample.

**Streaming.** Use an async HTTP client stream, forward each chunk to the client immediately, and keep an in-memory buffer for the cache write and accounting. If the upstream fails before the first chunk, retry or fall back; if it fails mid-stream, terminate the stream with an error event, never silently switch providers, and do not cache the partial response.

**Circuit breaker.** Three states: closed, open, half-open. Implemented in-house (about 100 lines, state in Redis so replicas agree) so the behaviour is understood and testable. A library is an acceptable fallback.

**Routing v1.** Pure rules from `config/routing.yaml`: if estimated prompt tokens < N and no code or reasoning keywords, use the cheap tier; otherwise the strong tier. Quality is checked in Week 5 by comparing routed answers with always-strong answers on about 100 prompts (LLM judge with a manual spot check of at least 20).

**Metrics (Prometheus).**

- `gw_requests_total{status,cache,provider,model}`
- `gw_request_duration_seconds` histogram, `gw_overhead_seconds` histogram
- `gw_ttfb_seconds` histogram
- `gw_tokens_total{direction,model}`, `gw_cost_usd_total{model}`
- `gw_rate_limited_total{reason}`
- `gw_circuit_state{provider,model}` gauge
- `gw_upstream_errors_total{provider,type}`

## 11. Tech stack, alternatives and reasons

**Language and runtime: Python 3.12+.** Alternatives: Go, Node.js (TypeScript), C++. Reason: fastest to build in, best ecosystem for embeddings and AI, and the owner already knows it. Go would give higher raw throughput but costs learning time; the performance targets are modest enough for async Python. A C++ or Go rewrite of a hot path is an optional stretch, not part of v1.

**Web framework: FastAPI.** Alternatives: Flask, Django, Starlette alone, Fastify. Reason: native async, first-class streaming responses, Pydantic validation, automatic OpenAPI docs. Flask is synchronous by default and awkward for streaming proxies; Django is heavier than needed.

**ASGI server: Uvicorn** (multiple workers in production via its worker option or Gunicorn with Uvicorn workers). Alternatives: Hypercorn, Granian. Reason: the default pairing with FastAPI, widely documented, good enough for the targets.

**HTTP client: httpx (async).** Alternatives: aiohttp, requests. Reason: async, supports streaming and fine-grained timeouts, similar API to requests. `requests` blocks the event loop.

**Validation and settings: Pydantic v2 and pydantic-settings.** Alternatives: dataclasses with manual checks, marshmallow. Reason: already part of FastAPI; typed config from environment variables.

**Primary database: PostgreSQL 16.** Alternatives: SQLite, MySQL. Reason: concurrent writes from multiple workers, proper indexing for log queries, and what employers expect. SQLite is simpler but has write-concurrency limits and would need migrating later.

**DB access and migrations: SQLAlchemy 2 (async) with asyncpg, and Alembic.** Alternatives: raw asyncpg, SQLModel, Tortoise ORM. Reason: industry standard, mature migration tooling. Raw SQL is faster to start but harder to maintain.

**Cache, counters and breaker state: Redis Stack.** Alternatives: Memcached, in-process dictionaries, Dragonfly, KeyDB. Reason: atomic Lua scripts for rate limiting, TTLs, shared state across replicas, and Redis Stack adds vector search so one service covers caching and the semantic index. Memcached lacks scripting and vectors; in-process state breaks with more than one worker.

**Vector search: Redis Stack vector index (HNSW).** Alternatives: pgvector, FAISS in memory, Qdrant, Chroma. Reason: Redis is already required, so there is no extra service, and lookup latency is low. pgvector is a strong alternative if Redis vector search proves awkward; Qdrant or Chroma add another service for no benefit at this scale.

**Embeddings: sentence-transformers `all-MiniLM-L6-v2` (local, CPU).** Alternatives: OpenAI embeddings, Gemini embeddings, larger local models (for example bge-small). Reason: free, no network hop, small and fast on CPU, good enough for short-prompt similarity. Hosted embeddings add cost and latency and undermine the cost-saving story. Compare one larger model in Week 3 if time allows.

**Token counting: tiktoken (approximate for non-OpenAI models; flagged as estimated).** Alternatives: per-provider tokenizers, character-based heuristics. Reason: fast and simple; exact counts come from provider usage fields whenever available.

**Rate limiting: custom token bucket in Redis Lua.** Alternatives: fixed window, sliding window log, the `slowapi` library, `limits` library. Reason: token buckets allow bursts while enforcing an average rate, the Lua script makes it atomic, and it can account for tokens, which generic libraries handle poorly.

**Circuit breaker: custom implementation.** Alternatives: `pybreaker`, `aiobreaker`, `tenacity` (retries only). Reason: shared state in Redis, and understanding the mechanism is part of the learning goal. `tenacity` may still be used for retry and backoff logic.

**Logging: structlog (JSON logs) plus Postgres request log table.** Alternatives: stdlib logging only, loguru. Reason: structured logs are queryable and carry the request ID.

**Metrics and dashboards: prometheus-client, Prometheus, Grafana.** Alternatives: OpenTelemetry with a vendor backend, Datadog, a custom React dashboard. Reason: free, standard in industry, and a Grafana dashboard is hours of work instead of days. A custom UI is out of scope.

**Mock LLM server: custom small FastAPI app.** Alternatives: WireMock, recorded fixtures, always using real providers. Reason: configurable latency, token counts and failure rates are needed for repeatable load and outage tests at zero cost.

**Real providers for realism: Ollama (local) plus one hosted free tier with an OpenAI-compatible endpoint (for example Groq or Gemini).** Alternatives: paid OpenAI or Anthropic APIs. Reason: no spend; the adapter works with any OpenAI-compatible endpoint. Check current free-tier limits and terms before starting.

**Load testing: k6.** Alternatives: Locust, wrk, hey. Reason: scriptable, accurate percentile output, scenarios for ramp-up and spikes; Locust (Python) is an acceptable substitute.

**Testing: pytest, pytest-asyncio, respx (mock httpx), testcontainers or docker compose for integration.** Alternatives: unittest, mocking everything. Reason: standard, async-friendly, realistic integration tests against real Redis and Postgres.

**Packaging and tooling: uv (or pip with `pyproject.toml`), Docker, docker compose, ruff, mypy, pre-commit, GitHub Actions for CI.** Alternatives: Poetry, Makefile-only workflows, GitLab CI. Reason: fast installs, reproducible builds, free CI.

**Deployment: single VM or small PaaS running docker compose, behind Caddy or Nginx for TLS.** Alternatives: Kubernetes, serverless. Reason: simplest thing that gives a live demo link. Kubernetes is overkill for v1. Choose a host after checking current free or low-cost options.

## 12. Repository structure and configuration

```
llm-gateway/
  app/
    main.py            # FastAPI app, middleware, routes
    api/               # chat.py, models.py, admin.py, health.py
    core/              # config.py, auth.py, errors.py, logging.py
    pipeline/          # ratelimit.py, cache.py, router.py, breaker.py, retry.py
    providers/         # base.py, openai_compat.py, mock.py
    db/                # models.py, session.py, migrations/
    metrics.py
  mock_llm/            # standalone mock provider service
  config/              # models.yaml, routing.yaml, pricing.yaml
  bench/               # replay.py, workload builder, k6 scripts, results/
  tests/               # unit/, integration/, contract/
  docker-compose.yml
  Dockerfile
  README.md
  docs/                # architecture diagram, decisions log, case study
```

**Environment variables (minimum):** `DATABASE_URL`, `REDIS_URL`, `ADMIN_TOKEN`, `PROVIDER_<NAME>_API_KEY`, `LOG_PROMPTS` (default false), `SEMANTIC_THRESHOLD` (default 0.92), `CACHE_TTL_SECONDS` (default 86400), `CACHE_MAX_TEMPERATURE` (default 0.3).

**`models.yaml` shape (example):**

```yaml
aliases:
  fast:
    candidates:
      - {provider: groq, model: small-model}
      - {provider: mock, model: mock-small}
  strong:
    candidates:
      - {provider: groq, model: large-model}
  auto:
    router: rules
    tiers: {cheap: fast, strong: strong}
```

Model names above are placeholders; use whichever models the chosen providers currently offer.

## 13. Testing and benchmarking plan

**Test layers:** unit tests (rate limiter math, cache key construction, breaker transitions, router rules); integration tests against real Redis and Postgres via compose with the mock provider; contract test using the official OpenAI SDK (streaming and non-streaming); failure-injection tests (provider 500s, timeouts, mid-stream disconnects); load tests with k6.

**Benchmark methodology (so the numbers are credible and reproducible):**

- Record the machine spec (CPU, RAM) and software versions in every result file.
- Warm up for 60 s, then run at least 3 times and report the median.
- **Workload:** build a fixed set of about 10,000 prompts from a public dataset (for example Databricks Dolly, which has a permissive licence; check the licence of any other dataset such as ShareGPT before publishing derived data). Because cache hit rate depends on repetition, the workload must include a **documented mix of exact repeats and paraphrases** (for example 20% exact, 20% paraphrased, 60% unique, paraphrases generated by a script and spot-checked). Always state the mix next to the hit rate.
- **Cost:** computed from the price table at published list prices; state the price source and date.
- **Wrong-hit rate:** hand-label at least 200 semantic hits per threshold setting (or a smaller hand-labelled set plus an LLM judge verified on a sample).
- **Overhead:** gateway latency minus direct-to-mock latency, with the mock set to zero latency, then repeat with realistic latency.
- **Outage test:** mock primary set to fail 30% of requests; report success rate with and without fallback and breaker.
- Results are committed as files in `bench/results/` with the script versions that produced them.

## 14. Delivery plan (6 weeks)

**Week 1: working pass-through.** Repo, compose stack, mock server, OpenAI-compatible endpoint, streaming, API keys, benchmark script skeleton and first baseline. *Acceptance:* OpenAI SDK contract test passes streaming and non-streaming; baseline overhead recorded.

**Week 2: control and measurement.** Redis token bucket (requests and tokens), request logging, cost accounting, metrics endpoint. *Acceptance:* over-limit requests get 429 with correct headers; usage report per key is accurate within 2% of provider usage fields.

**Week 3: caching.** Exact cache, then semantic cache, threshold sweep. *Acceptance:* table of threshold vs hit rate vs wrong-hit rate; per-key isolation test passes; chosen default threshold justified in the decisions log.

**Week 4: reliability.** Timeouts, retries, fallback, circuit breaker. *Acceptance:* with 30% injected failures, at least 99% success; breaker opens and recovers as specified; mid-stream failure behaviour tested.

**Week 5: routing and dashboards.** Rule-based router, Grafana dashboard. *Acceptance:* routed answers judged equivalent to always-strong on at least 90% of the 100-prompt evaluation set (or the actual figure is reported); dashboard shows all panels listed in FR-8.4. If time is short, simplify routing and keep weeks 1 to 4 solid.

**Week 6: proof and packaging.** Load tests, final benchmark run, deployment with live URL, README with architecture diagram, decisions log, one-page case study. *Acceptance:* every number in the case study traces to a file in `bench/results/`.

**Definition of done (whole project):** all Must requirements implemented and tested; CI green; `docker compose up` works from a clean clone; live demo reachable; benchmark report and case study published.

## 15. Assumptions, defaults and open questions

The following defaults are assumed. The owner may change them; the developer should proceed with the default if no answer is given.

- **Repository:** public GitHub repo, MIT licence.
- **Providers for real-model testing:** Ollama locally plus one hosted OpenAI-compatible free tier. The mock server is used for load and outage tests.
- **Hosting:** single VM with docker compose.
- **Embedding model:** `all-MiniLM-L6-v2`.
- **Performance targets:** as in sections 2 and 7, revisited after the Week 1 baseline.
- **Hot-path rewrite in C++ or Go:** not in v1.
- **Prompt logging:** off by default.

**Open questions for the owner** (do not block work): preferred hosting provider; whether to publish benchmark datasets or only scripts; naming of the project.

## 16. Risks and mitigations

- **Wrong semantic cache hits:** conservative threshold, context-hash matching, low-temperature only, per-key isolation, measured and reported.
- **Provider free-tier limits or changes:** use the mock for all load tests; keep real-provider tests small; adapters are config-driven.
- **Streaming complexity:** build and test streaming in Week 1, before any feature depends on it.
- **Python performance ceiling:** measure early; profile before optimising; scale with workers; hot-path rewrite is an optional stretch.
- **Embedding latency blocking the event loop:** run embeddings in a thread pool; report semantic-path latency separately.
- **Scope creep:** anything not listed under in-scope is deferred; routing is the first feature to cut if time runs short.

## 17. Glossary

- **Token:** the unit of text an LLM reads and writes; providers bill per token.
- **RPM / TPM:** requests per minute / tokens per minute.
- **Token bucket:** a rate limiting method where a bucket refills at a steady rate and each request takes tokens out; allows short bursts.
- **Embedding:** a numeric vector representing the meaning of text.
- **Cosine similarity:** a score from -1 to 1 measuring how close two embeddings are in meaning.
- **Semantic cache:** a cache that returns a stored answer for a new prompt whose meaning is close enough to a previous one.
- **SSE (Server-Sent Events):** the streaming format used by LLM APIs to send a response piece by piece.
- **TTFB:** time to first byte, how long until the client receives the first part of a response.
- **p50 / p95:** the latency that 50% / 95% of requests are faster than.
- **Circuit breaker:** a pattern that stops sending traffic to a failing provider for a short time, then tests it again.
