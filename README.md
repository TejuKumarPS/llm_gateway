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
- `GET /v1/models` — list configured model aliases in OpenAI format (Bearer API key auth)
- `POST /v1/chat/completions` — streaming SSE and non-streaming proxy pass-through to configured providers (`mock`, OpenAI-compatible; Bearer API key auth)
- `POST / GET / PATCH / DELETE /admin/keys` — API key management protected by `ADMIN_TOKEN`

### Mock LLM server (`mock_llm/`)

Standalone OpenAI-compatible mock server on port `8001` (`POST /v1/chat/completions`, both non-streaming JSON and SSE streaming with `stream: true`), configured via `MOCK_LATENCY_MS`, `MOCK_TOKEN_DELAY_MS`, `MOCK_ERROR_RATE`, `MOCK_ERROR_STATUS_CODE`, and `MOCK_OUTPUT_TOKENS`.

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
