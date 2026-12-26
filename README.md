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
- `POST /v1/chat/completions` — streaming SSE and non-streaming proxy pass-through to configured providers (`mock`, `mock_b`, OpenAI-compatible; Bearer API key auth, exact-match caching and **opt-in** `all-MiniLM-L6-v2` Redis HNSW semantic caching + `SemanticGuard` keyed by **routed alias**, per-key isolation, preceding-context hashing, LRU eviction up to `CACHE_MAX_ENTRIES`, max cached response size `CACHE_MAX_ENTRY_BYTES`, SSE replay, `X-GW-Cache: HIT-EXACT | HIT-SEMANTIC | MISS | BYPASS` headers, `X-GW-Provider: cache` on hits, and optional `X-GW-Similarity` when `DEBUG=true`, rule-based `auto` model routing configured in `config/routing.yaml` across `tokens -> code -> reasoning -> turns -> default` with `X-GW-Route: <alias>` override (`400` on unknown alias) and `X-GW-Route-Reason` response header + `gw_routed_total{tier,reason}` metric, per-key atomic RPM + TPM token bucket rate limiting with admission token reservation and post-completion refund, plus bounded reliability, ordered fallback chains, and Redis-backed circuit breakers: `3 s` connect / `15 s` TTFT / `30 s` stream-idle / `25 s` per-candidate timeout / `60 s` shared total deadline, `MAX_TOTAL_ATTEMPTS=4`, up to `2` full-jitter exponential retries + `Retry-After` capping on connect errors/timeouts/`429`/`5xx`, `20%` per-provider sliding-window retry budget, fallback across ordered candidates on exhausted retryables and `401`/`403`/`404` while never falling back on `400`/`413`/`422`, Redis Lua per-`(provider, model)` circuit breakers opening at `5` consecutive failures or `50%` over `20` attempts (`min_samples=10`) with single-lease half-open probes and `503 circuit_open` + `Retry-After` when all eligible candidates are open, `X-GW-Fallback: off` override, `CACHE_FALLBACK_RESPONSES=false` cache protection, pre-first-byte streaming fallback/retries only, and immediate client-disconnect cancellation). Successful positive-limit and `429` responses include `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Remaining-Requests`, `X-RateLimit-Limit-Tokens`, `X-RateLimit-Remaining-Tokens` (post-refund on non-streaming responses; post-reservation / pre-refund on streaming responses because headers precede the stream body), and `X-RateLimit-Reset` (Unix epoch seconds from the Redis server clock), and `429` responses include `Retry-After` (seconds until the next token refills). Keys with `rpm_limit=0` or `tpm_limit=0` are unlimited for that dimension. Note: because TPM admission reserves `prompt_estimate + max_tokens` (or `DEFAULT_MAX_TOKENS=1024` when omitted) until the response completes, clients should set `max_tokens` explicitly on short requests to avoid temporarily reserving a large share of their TPM bucket. Note on caching: requests omitting `temperature` default to `1.0` (`BYPASS`), so requests and benchmark workloads intending to hit exact or semantic cache must set `temperature: 0` (or `<= CACHE_MAX_TEMPERATURE=0.3`). Optional headers: `X-GW-Cache: bypass` or `X-GW-Cache: no-store`; `X-GW-Route: <alias>`; `X-GW-Fallback: off` to restrict execution to the primary candidate only.
- `POST / GET / PATCH / DELETE /admin/keys` — API key management protected by `ADMIN_TOKEN`
- `GET /admin/usage?key_id=&from=&to=` — aggregated requests, prompt/completion tokens, virtual/reference USD cost (`config/pricing.yaml`; entries carry `verified` / `verified_on` metadata), and cache hit ratio per key and per model, backed by non-blocking async Postgres `request_logs` (`ts` stored as timezone-aware UTC; `from`/`to` filter the half-open interval `[from, to)`, inclusive start and exclusive end; `LOG_PROMPTS=false`)
- `GET /admin/circuits` & `POST /admin/circuits/{provider}/{model}/reset` — inspect configured candidate circuit states (`state`, `open_until`, `consecutive_failures`, `error_rate`) or force a circuit `closed`, protected by `ADMIN_TOKEN` (unknown `(provider, model)` pairs return `404` without echoing input)

### Upstream error & fallback mapping

| Upstream failure | Retry same candidate | Fall back to next candidate | Client error when chain stops |
|---|---|---|---|
| `400`, `413`, `422` | No | **No** | `400` (`invalid_request_error`, never counted in circuits) |
| `401`, `403` | No | Yes | `502` (`upstream_error`, `upstream_auth_error`) |
| `404` | No | Yes (model/route missing on candidate) | `502` (`upstream_error`) when all candidates fail |
| `429`, `5xx`, connect error, timeout | Yes (up to `UPSTREAM_MAX_RETRIES=2`, unless half-open probe) | Yes | `502` (`upstream_error`), or `504` (`gateway_timeout`) if shared total deadline expired |
| All eligible candidates have open circuits | — | — | `503` (`service_unavailable_error`, `code="circuit_open"`, `Retry-After`) |
| Mid-stream error after first SSE chunk | No | **No** | Existing SSE error event + `data: [DONE]` (counted as circuit failure) |

> **Note — Circuit breaker hang-detection latency:** Because a passive circuit breaker records outcomes only after an attempt finishes or times out, tripping on a silently hanging provider still incurs up to `UPSTREAM_CANDIDATE_TIMEOUT_SECONDS` (`25` s) on the first `CIRCUIT_FAILURE_THRESHOLD` (`5`) sequential requests (`~125` s total) and on all concurrent in-flight attempts admitted while the circuit was still `closed`. Lowering `UPSTREAM_CANDIDATE_TIMEOUT_SECONDS`, adding slow-call latency thresholds, or counting stalled in-flight attempts were considered to reduce this window but are intentionally left unimplemented to avoid false trips on slow legitimate completions (see [docs/decisions.md](docs/decisions.md)).

### Mock LLM server (`mock_llm/`)

Standalone OpenAI-compatible mock server on port `8001` (`mock-llm`) and secondary fallback instance on port `8002` (`mock-llm-b`) supporting `POST /v1/chat/completions` (both non-streaming JSON and SSE streaming with `stream: true`), configured via `MOCK_LATENCY_MS`, `MOCK_HANG_SECONDS` (delayed response for timeout/circuit tests), `MOCK_TOKEN_DELAY_MS`, `MOCK_ERROR_RATE`, `MOCK_ERROR_SEQUENCE` (supports `ok`, `fail`, status codes, and `hang`), `MOCK_ERROR_STATUS_CODE`, and `MOCK_OUTPUT_TOKENS`.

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

> **Note — Why semantic caching is opt-in (`SEMANTIC_CACHE_DEFAULT_ENABLED=false`):** Exact-match caching is always on for eligible keys, whereas semantic caching is disabled by default (`SEMANTIC_CACHE_DEFAULT_ENABLED=false`, overridable per API key via `semantic_cache_enabled` on `POST /admin/keys` and `PATCH /admin/keys/{id}`). In our [S16 benchmark sweep](bench/results/semantic_threshold_sweep.md), cosine similarity alone suffered high false hits on synthetic/curated near-misses (`70.6%` (`120/170`) at `0.92`, and `24.7%` (`42/170`) at `0.98`). Adding the post-retrieval `SemanticGuard` (`111.97 µs` per match in latest run) reduced benchmark near-miss wrong hits to `7.6%` (`13/170`, 95% CI `[4.5%, 12.6%]`) at `0.92` and `4.7%` (`8/170`, CI `[2.4%, 9.0%]`) at `0.98` while keeping `90.3%` (`271/300`) paraphrase hits at `0.92`, but `9/10` unmodeled tricky cases still pass the guard and all 95% CI upper bounds remain above `3%`. Because this partly synthetic benchmark does not satisfy the `<= 3%` rule or measure a production wrong-hit rate, the opt-in default is the safety control. Note also that Dolly-derived files live only in gitignored `bench/scratch/`.

### Known limitations (semantic cache, guard, and threshold evaluation)

- **Labelling rule (prompt equivalence):** In all `250/250` rows of the hand-labelled candidate CSV (`bench/scratch/semantic_candidates_to_label.csv`), `mock_llm` produced identical deterministic strings for `cached_response` and `fresh_response`, so human labels assess **prompt equivalence** only.
- **Label distribution & enrichment (`165` correct, `85` incorrect; `20` rows `< 0.92`):** The candidate sample (`>= 0.80`) is intentionally enriched with synthetic/curated adversarial near-misses (`34.0%` incorrect), with only `20/250` rows below `0.92`. On the labelled rows ([semantic_labels_evaluation.md](bench/results/semantic_labels_evaluation.md)):
  - At `0.92` (retained default): **No-Guard `70.0%` (`161/230`, 95% CI `[63.8%, 75.5%]`)** vs **With-Guard `95.8%` (`161/168`, CI `[91.6%, 98.0%]`)**, with `62` matches rejected (`0` correct, `62` incorrect) and `7` misses passing the guard (`8` overall across `>= 0.80`).
  - Across `0.80`–`0.98` **With-Guard** / **No-Guard**: `0.80` (`95.4%` `[91.1%, 97.6%]` vs `66.0%` `[59.9%, 71.6%]`), `0.90` (`95.3%` vs `68.6%`), `0.94` (`96.1%` `[91.8%, 98.2%]` vs `70.8%`), `0.96` (`95.8%` `[90.5%, 98.2%]` vs `69.3%`), and `0.98` (`91.7%` `[80.5%, 96.7%]` vs `64.7%` `[52.8%, 75.0%]`).
- **Why `SEMANTIC_THRESHOLD` stays `0.92` despite `rule_satisfied=false`:** Neither guard-off nor guard-on results meet the pre-committed `<= 3.0%` near-miss rule (`decisions.md`). The tool's automatic fallback recommended `0.98`, but raising `0.92 -> 0.98` loses roughly two-thirds to three-quarters of paraphrase recall (`90.3%` -> `24.0%`) while precision drops (`95.8%` -> `91.7%` with guard; `70.0%` -> `64.7%` without guard). We keep `0.92` and rely on `SEMANTIC_CACHE_DEFAULT_ENABLED=false` (opt-in per key) as the safety control.
- **Eight guard misses (`7` at `>= 0.92`, `1` at `< 0.92`):** Uncaught `incorrect` pairs fall into five blind spots — **units** (`10 mg` vs `10 g`, `10 ms` vs `10 s`), **date order** (`03/04/2025` vs `04/03/2025`), **implicit opposites** (`rely on` vs `avoid`, `rarely` vs `frequently`, `most` vs `least`), **swapped subjects** (`dog chases a cat` vs `cat chases a dog`), and **double negation** (`... do not?` vs `... do not not?`).
- **No tuning without a held-out set:** Do **not** tune `SemanticGuard` rules against these `250` labelled pairs; expanding heuristics to pass inspected misses requires a separate held-out test set.

## Observability (Prometheus & Grafana)

`docker compose up` starts pinned `prometheus` (`prom/prometheus:v2.55.1`, bound to `127.0.0.1:9090`) and `grafana` (`grafana/grafana:11.3.0`, bound to `127.0.0.1:3000`) alongside the gateway:

- **Prometheus scrape & alert rules:** Scrapes `gateway:8000/metrics` every `5 s` using `ADMIN_TOKEN` written to `/tmp/gw_admin_token` at container startup (`credentials_file`, never committed in YAML; see [deploy/prometheus/prometheus.yml](deploy/prometheus/prometheus.yml)). Evaluates alert rules in [deploy/prometheus/alerts.yml](deploy/prometheus/alerts.yml) (`GatewayCircuitOpen` > 1 min, `GatewayFallbackMisconfig4xx` on `401`/`403`/`404`, `GatewayDroppedLogs` > 0, `GatewayHigh5xxRate` > 5%). Validate locally with:
  ```bash
  docker run --rm -v "${PWD}/deploy/prometheus:/etc/prometheus:ro" --entrypoint /bin/sh prom/prometheus:v2.55.1 \
    -c "touch /tmp/gw_admin_token && promtool check config /etc/prometheus/prometheus.yml && promtool check rules /etc/prometheus/alerts.yml"
  ```
- **Opening Grafana:** Visit [http://127.0.0.1:3000](http://127.0.0.1:3000) (anonymous access is disabled) and sign in with `GF_SECURITY_ADMIN_USER` (default `admin`) and `GF_SECURITY_ADMIN_PASSWORD` from `.env` (`.env.example` provides a placeholder).
- **Provisioned dashboard:** Automatically loaded into folder **LLM Gateway** -> **LLM Gateway Overview** from [deploy/grafana/dashboards/llm_gateway.json](deploy/grafana/dashboards/llm_gateway.json) via [deploy/grafana/provisioning/](deploy/grafana/provisioning/).

Run the Week 4 outage & circuit-breaker benchmark (`Scenarios A/B/C` x `Configs 1/2/3` at concurrency `5` and `20`, `3 s` candidate timeout across `3` runs x `20 s`, plus a separate `25 s` default-timeout run on `Scenario C + Config 3`):

```bash
python -m bench.outage_benchmark
# Print manual compose env commands without auto-recreating containers:
python -m bench.outage_benchmark --print-manual-steps
```

Results are saved to [bench/results/outage_benchmark.json](bench/results/outage_benchmark.json) and [bench/results/outage_benchmark.md](bench/results/outage_benchmark.md). Under hanging primary traffic (`Scenario C`), fallback-only (`Config 2`) recovers `100.00%` availability but stalls every request (`p50 = 3021.984 ms` at `c=5`, `3038.534 ms` at `c=20`), whereas adding the circuit breaker (`Config 3`) opens in `3.223 s` (`c=5`) / `3.132 s` (`c=20`) and cuts steady-state median latency to `58.471 ms` (`c=5`) / `233.480 ms` (`c=20`). At the default `25 s` candidate timeout (`c=20`, `45 s` run), the initial `20` in-flight requests wait `~25.5 s`, open the circuit at `25.533 s`, and reach `p50 = 231.730 ms` (`p99 = 25470.045 ms`). Under `30%` fast `500`s (`Scenario A`), fallback-only already reaches `100.00%` (`p50 = 63.328 ms` at `c=5`), while the breaker trims `p95` (`287.728 -> 89.546 ms`) at a small `p50` check cost (`+2.0 ms` at `c=5`, `+18.6 ms` at `c=20`) while taking the remaining `70%` healthy primary capacity offline for `30 s` once a stochastic burst trips the breaker.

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
deploy/        # Prometheus scrape/alert rules and Grafana provisioning/dashboards
bench/         # Benchmark and load-test tooling, results
tests/         # Unit, integration and contract tests
docs/          # Spec, architecture, decisions log
```

## License

MIT
