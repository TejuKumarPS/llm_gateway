# Outage & Circuit Breaker Benchmark (S20)

- **Timestamp (UTC):** 2026-12-24T16:41:37.698371+00:00
- **Matrix Config:** `UPSTREAM_CANDIDATE_TIMEOUT_SECONDS=3.0` s, `MOCK_HANG_SECONDS=10.0` s (Scenario C), 3 runs x 20 s per cell (median reported), cache bypassed (`X-GW-Cache: bypass`), zero-latency healthy secondary (`mock_b`), circuit state reset before every run.

## Standard Matrix (`candidate_timeout = 3 s`, 18 Cells)

| Scenario | Config | Concurrency | Success Rate | p50 (ms) | p95 (ms) | p99 (ms) | Slower Than 3 s | Time to Open |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: 30% fast 500s | 1: No fallback | 5 | 84.14% | 60.144 | 288.695 | 563.907 | 0 | n/a |
| A: 30% fast 500s | 1: No fallback | 20 | 84.43% | 188.354 | 713.259 | 1185.436 | 0 | n/a |
| A: 30% fast 500s | 2: Fallback only | 5 | 100.00% | 63.328 | 287.728 | 496.898 | 0 | n/a |
| A: 30% fast 500s | 2: Fallback only | 20 | 100.00% | 233.956 | 764.532 | 1207.720 | 0 | n/a |
| A: 30% fast 500s | 3: Fallback + circuit breaker | 5 | 100.00% | 65.352 | 89.546 | 199.412 | 0 | 1.853 s (3/3) |
| A: 30% fast 500s | 3: Fallback + circuit breaker | 20 | 100.00% | 252.575 | 309.591 | 424.780 | 0 | 0.709 s (3/3) |
| B: 100% fast 500s | 1: No fallback | 5 | 0.00% | 60.186 | 279.271 | 479.630 | 0 | n/a |
| B: 100% fast 500s | 1: No fallback | 20 | 0.00% | 199.107 | 767.515 | 1246.309 | 0 | n/a |
| B: 100% fast 500s | 2: Fallback only | 5 | 100.00% | 68.714 | 327.314 | 579.775 | 0 | n/a |
| B: 100% fast 500s | 2: Fallback only | 20 | 100.00% | 325.775 | 853.420 | 1343.864 | 0 | n/a |
| B: 100% fast 500s | 3: Fallback + circuit breaker | 5 | 100.00% | 63.905 | 84.507 | 104.768 | 0 | 0.181 s (3/3) |
| B: 100% fast 500s | 3: Fallback + circuit breaker | 20 | 100.00% | 238.855 | 322.668 | 499.023 | 0 | 0.303 s (3/3) |
| C: Primary hangs | 1: No fallback | 5 | 0.00% | 3017.288 | 3052.607 | 3072.720 | 35 | n/a |
| C: Primary hangs | 1: No fallback | 20 | 0.00% | 3022.413 | 3137.206 | 3164.559 | 140 | n/a |
| C: Primary hangs | 2: Fallback only | 5 | 100.00% | 3021.984 | 3099.051 | 3118.855 | 35 | n/a |
| C: Primary hangs | 2: Fallback only | 20 | 100.00% | 3038.534 | 3622.428 | 3662.965 | 140 | n/a |
| C: Primary hangs | 3: Fallback + circuit breaker | 5 | 100.00% | 58.471 | 77.984 | 100.661 | 6 | 3.223 s (3/3) |
| C: Primary hangs | 3: Fallback + circuit breaker | 20 | 100.00% | 233.480 | 318.351 | 3233.744 | 21 | 3.132 s (3/3) |

## Separate Default-Timeout Run (`candidate_timeout = 25 s`, Scenario C + Config 3)

- Executed **1 run** for `45` s at concurrency `20` with `UPSTREAM_CANDIDATE_TIMEOUT_SECONDS=25.0` s and `MOCK_HANG_SECONDS=35` s.

| Scenario | Config | Concurrency | Run Duration (s) | Success Rate | p50 (ms) | p95 (ms) | p99 (ms) | Slower Than 25 s | Time to Open |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C: Primary hangs | 3: Fallback + circuit breaker | 20 | 45 | 100.00% | 231.730 | 295.177 | 25470.045 | 20 | 25.533 s (1/1) |

## Methodology and Caveats

- **Detection cost:** Because the circuit breaker is passive (recording outcomes after each attempt finishes or times out), all requests in flight before `CIRCUIT_FAILURE_THRESHOLD=5` failures complete still wait the full candidate timeout (`3 s` in the matrix, `25 s` in the default-timeout run).
- **Intermittent failures (Scenario A):** S17 in-candidate retries recover many transient `500`s before fallback is needed, so the circuit breaker adds little value unless `5` consecutive failures or `>=50%` over `20` attempts occur.
- **Shared laptop environment:** Load generator, gateway, Postgres, Redis Stack, and both mock services share a single Windows laptop via Docker Desktop/WSL2; CPU and loopback scheduling contention affect tail latencies at concurrency 20.
- **Synthetic mock providers:** `mock-llm` and `mock-llm-b` return fixed-size outputs with zero network jitter or real inference queue contention; results reflect gateway state-machine mechanics rather than real LLM provider behavior.
- **Zero threshold tuning:** All circuit thresholds (`failure_threshold=5`, `error_rate_threshold=0.5`, `window_size=20`, `min_samples=10`, `open_seconds=30`, `probe_timeout_seconds=10`) remain untouched defaults.

## Machine Spec & Versions

- **OS:** Windows-11-10.0.26200-SP0
- **CPU:** AMD Ryzen 5 5600H with Radeon Graphics (physical=6, logical=12)
- **RAM:** 15.34 GB
- **Docker Desktop:** yes (docker_cpus=12, docker_ram_gb=7.43)
- **Python:** 3.12.0
- **Key packages:** fastapi=0.165.0, uvicorn=0.55.0, httpx=0.29.0, pydantic=2.14.4, sqlalchemy=2.1.9, asyncpg=0.32.0, redis=5.3.1, tiktoken=0.14.0, structlog=25.5.0, openai=2.54.0
