# LLM Gateway

A reverse-proxy gateway for LLM providers that adds caching, rate limiting, reliability and observability to LLM API calls.

## Status

🚧 **Under active development** – see [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) for the full specification.

## Quick start

```bash
# 1. Copy the example env file and edit as needed
cp .env.example .env

# 2. Start all services
docker compose up --build

# 3. Health checks
curl http://localhost:8000/healthz
# → {"status": "ok"}
curl http://localhost:8001/healthz
# → {"status": "ok"} (mock LLM server)
```

### Endpoints (implemented so far)

- `GET /healthz` — liveness check
- `GET /readyz` — readiness check (requires semantic embedder loaded, Redis `PING`, and Postgres `SELECT 1`)
- `GET /metrics` — Prometheus text exposition metrics (protected by `ADMIN_TOKEN` by default; set `METRICS_PUBLIC=true` only on internal networks)
- `GET /v1/models` — list configured model aliases in OpenAI format (Bearer API key auth)
- `POST /v1/chat/completions` — streaming SSE and non-streaming proxy pass-through to configured providers (`mock`, OpenAI-compatible; Bearer API key auth, exact-match caching and **opt-in** `all-MiniLM-L6-v2` Redis HNSW semantic caching + `SemanticGuard` with per-key isolation, preceding-context hashing, LRU eviction up to `CACHE_MAX_ENTRIES`, max cached response size `CACHE_MAX_ENTRY_BYTES`, SSE replay, `X-GW-Cache: HIT-EXACT | HIT-SEMANTIC | MISS | BYPASS` headers, `X-GW-Provider: cache` on hits, and optional `X-GW-Similarity` when `DEBUG=true`, plus per-key atomic RPM + TPM token bucket rate limiting with admission token reservation and post-completion refund). Successful positive-limit and `429` responses include `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Remaining-Requests`, `X-RateLimit-Limit-Tokens`, `X-RateLimit-Remaining-Tokens` (post-refund on non-streaming responses; post-reservation / pre-refund on streaming responses because headers precede the stream body), and `X-RateLimit-Reset` (Unix epoch seconds from the Redis server clock), and `429` responses include `Retry-After` (seconds until the next token refills). Keys with `rpm_limit=0` or `tpm_limit=0` are unlimited for that dimension. Note: because TPM admission reserves `prompt_estimate + max_tokens` (or `DEFAULT_MAX_TOKENS=1024` when omitted) until the response completes, clients should set `max_tokens` explicitly on short requests to avoid temporarily reserving a large share of their TPM bucket. Note on caching: requests omitting `temperature` default to `1.0` (`BYPASS`), so requests and benchmark workloads intending to hit exact or semantic cache must set `temperature: 0` (or `<= CACHE_MAX_TEMPERATURE=0.3`). Optional cache bypass headers: `X-GW-Cache: bypass` or `X-GW-Cache: no-store`.
- `POST / GET / PATCH / DELETE /admin/keys` — API key management protected by `ADMIN_TOKEN`
- `GET /admin/usage?key_id=&from=&to=` — aggregated requests, prompt/completion tokens, virtual/reference USD cost (`config/pricing.yaml`; entries carry `verified` / `verified_on` metadata), and cache hit ratio per key and per model, backed by non-blocking async Postgres `request_logs` (`ts` stored as timezone-aware UTC; `from`/`to` filter the half-open interval `[from, to)`, inclusive start and exclusive end; `LOG_PROMPTS=false`)

### Mock LLM server (`mock_llm/`)

Standalone OpenAI-compatible mock server on port `8001` (`POST /v1/chat/completions`, both non-streaming JSON and SSE streaming with `stream: true`), configured via `MOCK_LATENCY_MS`, `MOCK_TOKEN_DELAY_MS`, `MOCK_ERROR_RATE`, `MOCK_ERROR_STATUS_CODE`, and `MOCK_OUTPUT_TOKENS`.

## Testing & CI

Install development dependencies (including the official `openai` SDK for contract tests):

```bash
pip install -r requirements-dev.txt
```

Run linting, migrations, and the full test suite (unit, OpenAI SDK contract, and Postgres/Redis integration tests):

```bash
ruff check .
alembic upgrade head
pytest -v -rs -m "not slow"
# Optional: run slow test with real all-MiniLM-L6-v2 embeddings
RUN_SLOW=1 pytest -v -rs -m slow
```

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff check .`, `alembic upgrade head`, and `pytest` against Postgres 16 (`5433:5432`) and Redis Stack (`6379:6379`) service containers on every push and pull request to `main`.

## Benchmarks

Run the Week 1 baseline overhead benchmark (60 s warmup + 3 measured runs, direct-to-mock vs through-gateway) against the running Docker Compose stack (`MOCK_LATENCY_MS=0`, `MOCK_TOKEN_DELAY_MS=0`, using `ADMIN_TOKEN` or `GATEWAY_API_KEY` from environment):

```bash
python -m bench.baseline_overhead
```

Results are saved to [bench/results/week1_baseline.json](bench/results/week1_baseline.json) and [bench/results/week1_baseline.md](bench/results/week1_baseline.md) (alongside 30s and low-concurrency runs in [week1_baseline_30s.md](bench/results/week1_baseline_30s.md) and [week1_baseline_c5.md](bench/results/week1_baseline_c5.md)). Benchmark workloads testing cached paths must set `temperature: 0` (or `<= CACHE_MAX_TEMPERATURE=0.3`), as omitted `temperature` defaults to `1.0` (`BYPASS`).

Run the Week 3 semantic threshold sweep (`databricks/databricks-dolly-15k` `CC-BY-SA-3.0` + hard seed pairs) and candidate CSV evaluation:

```bash
python -m bench.download_dolly
python -m bench.workload_builder
python -m bench.threshold_sweep
# After filling `human_label` (`correct` / `incorrect`) in bench/scratch/semantic_candidates_to_label.csv:
python -m bench.threshold_sweep --evaluate-labels bench/scratch/semantic_candidates_to_label.csv
```

> **Note — Why semantic caching is opt-in (`SEMANTIC_CACHE_DEFAULT_ENABLED=false`):** Exact-match caching is always on for eligible keys, whereas semantic caching is disabled by default (`SEMANTIC_CACHE_DEFAULT_ENABLED=false`, overridable per API key via `semantic_cache_enabled` on `POST /admin/keys` and `PATCH /admin/keys/{id}`). In our [S16 benchmark sweep](bench/results/semantic_threshold_sweep.md), cosine similarity alone suffered high false hits on synthetic/curated near-misses (`70.6%` (`120/170`) at `0.92`, and `24.7%` (`42/170`) at `0.98`). Adding the post-retrieval `SemanticGuard` (`122.17 µs` per match) reduced benchmark near-miss wrong hits to `7.6%` (`13/170`, 95% CI `[4.5%, 12.6%]`) at `0.92` and `4.7%` (`8/170`, CI `[2.4%, 9.0%]`) at `0.98` while keeping `90.3%` (`271/300`) paraphrase hits at `0.92`, but `9/10` unmodeled tricky cases (`implicit_negation`, units, dates, pronouns, swapped subjects) still pass the guard and all 95% CI upper bounds remain above `3%`. Because this partly synthetic benchmark does not satisfy the `<= 3%` rule or measure a production wrong-hit rate, the opt-in default is the safety control. Note also that Dolly-derived files live only in gitignored `bench/scratch/`.

See [docs/decisions.md](docs/decisions.md) for architecture and design trade-offs.

## Project structure

```
app/           # FastAPI gateway service
  api/         # Route handlers (health, chat, models, admin)
  core/        # Config, auth, error handling, logging
  pipeline/    # Rate limiter, cache, router, circuit breaker
  providers/   # Provider adapter interface and implementations
  db/          # SQLAlchemy models, session, Alembic migrations
mock_llm/      # Standalone mock LLM provider service
config/        # models.yaml, routing.yaml, pricing.yaml
bench/         # Benchmark and load-test tooling, results
tests/         # Unit, integration and contract tests
docs/          # Spec, architecture, decisions log
```

## License

MIT
