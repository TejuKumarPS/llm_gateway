# Week 1 Baseline Overhead Benchmark (S09)

- **Timestamp (UTC):** 2026-12-04T09:22:46.437013+00:00
- **Configuration:** 60s warmup, 3 measured runs (10s per target/mode), concurrency=20, `MOCK_LATENCY_MS=0`, `MOCK_TOKEN_DELAY_MS=0`, auth via real API key

## Median Results (3 Runs)

| Mode | Direct p50 (ms) | Gateway p50 (ms) | Overhead p50 (ms) | Direct p95 (ms) | Gateway p95 (ms) | Overhead p95 (ms) | Direct req/s | Gateway req/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-streaming | 50.010 | 77.177 | 27.168 | 77.065 | 211.668 | 134.603 | 368.73 | 225.36 |
| Streaming (TTFC) | 54.105 | 72.735 | 18.558 | 166.023 | 146.156 | not meaningful (measurement noise) | 279.17 | 81.98 |

- **Errors:** non-streaming direct=0, gateway=0; streaming direct=0, gateway=0

## Methodology and caveats

- Load generator and system under test share one Windows laptop via Docker Desktop/WSL2, adding local virtualization and loopback scheduling noise.
- Measured with 20 concurrent clients, 10 s measured runs per target/mode (after 60 s warmup), against one Uvicorn worker.
- Streaming and non-streaming throughput (`req/s`) are not comparable: streaming holds connections open across all SSE chunks and reports time-to-first-chunk (TTFC) latency, whereas throughput reflects full-stream completion rate.
- Any gateway-minus-direct difference where gateway p50 or p95 is lower than direct is marked `not meaningful (measurement noise)` and never presented as negative overhead.

## Spec Target Comparison (Section 7)

- Non-streaming overhead p50 target <= 5 ms: measured **27.168 ms**
- Non-streaming overhead p95 target <= 15 ms: measured **134.603 ms**
- Streaming TTFB/TTFC overhead p95 target <= 20 ms: measured not meaningful (measurement noise)
- Throughput target >= 300 req/s (on 2 vCPU / 4 GB): measured **225.36 req/s** (non-streaming)

## Configuration Comparison (All Runs)

| Config | Mode | Direct p50 (ms) | Gateway p50 (ms) | Overhead p50 (ms) | Direct p95 (ms) | Gateway p95 (ms) | Overhead p95 (ms) | Direct req/s | Gateway req/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c=20, 10s x 3 | Non-streaming | 50.010 | 77.177 | 27.168 | 77.065 | 211.668 | 134.603 | 368.73 | 225.36 |
| c=20, 10s x 3 | Streaming (TTFC) | 54.105 | 72.735 | 18.558 | 166.023 | 146.156 | not meaningful (measurement noise) | 279.17 | 81.98 |
| c=20, 30s x 3 | Non-streaming | 46.503 | 66.717 | 20.214 | 55.620 | 151.224 | 95.604 | 411.44 | 271.20 |
| c=20, 30s x 3 | Streaming (TTFC) | 48.931 | 69.150 | 20.219 | 64.839 | 130.928 | 66.089 | 359.78 | 92.27 |
| c=5, 10s x 3 | Non-streaming | 44.028 | 48.007 | 3.997 | 47.718 | 52.550 | 5.033 | 113.46 | 103.40 |
| c=5, 10s x 3 | Streaming (TTFC) | 44.746 | 48.027 | 3.345 | 50.092 | 54.166 | 4.074 | 107.38 | 73.30 |

## Machine Spec & Versions

- **OS:** Windows-11-10.0.26200-SP0
- **CPU:** AMD Ryzen 5 5600H with Radeon Graphics (physical=6, logical=12)
- **RAM:** 15.34 GB
- **Docker Desktop:** yes (docker_cpus=12, docker_ram_gb=7.43)
- **Python:** 3.12.0
- **Key packages:** fastapi=0.165.0, uvicorn=0.55.0, httpx=0.29.0, pydantic=2.14.4, sqlalchemy=2.1.9, asyncpg=0.32.0, redis=5.3.1, tiktoken=0.14.0, structlog=25.5.0, openai=2.54.0
