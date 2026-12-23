"""Unit tests for the S09 baseline overhead benchmark calculations and reporting."""

import json
from typing import Any

import httpx
import pytest

from bench.baseline_overhead import (
    ModeComparison,
    collect_machine_spec,
    percentile,
    render_markdown_summary,
    run_benchmark,
    summarize_latencies,
    summarize_three_runs,
)


def test_percentile_and_latency_summary() -> None:
    assert percentile([], 50.0) == 0.0
    assert percentile([4.2], 95.0) == 4.2
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 50.0) == 3.0
    assert percentile(values, 95.0) == pytest.approx(4.8)

    metrics = summarize_latencies([5.0, 1.0, 3.0, 2.0, 4.0], errors=1, elapsed_seconds=2.0)
    assert metrics.requests == 5
    assert metrics.errors == 1
    assert metrics.rps == 2.5
    assert metrics.p50_ms == 3.0
    assert metrics.p95_ms == 4.8
    assert metrics.mean_ms == 3.0


def test_summarize_three_runs_uses_median() -> None:
    runs = [
        ModeComparison(
            direct=summarize_latencies([1.0, 2.0], 0, 1.0),
            gateway=summarize_latencies([3.0, 5.0], 0, 1.0),
            overhead_p50_ms=2.5,
            overhead_p95_ms=3.5,
        ),
        ModeComparison(
            direct=summarize_latencies([2.0, 4.0], 0, 1.0),
            gateway=summarize_latencies([6.0, 10.0], 1, 1.0),
            overhead_p50_ms=5.0,
            overhead_p95_ms=6.0,
        ),
        ModeComparison(
            direct=summarize_latencies([10.0, 20.0], 0, 1.0),
            gateway=summarize_latencies([20.0, 40.0], 0, 1.0),
            overhead_p50_ms=15.0,
            overhead_p95_ms=20.0,
        ),
    ]
    summary = summarize_three_runs(runs)
    assert summary["runs"] == 3
    assert summary["median_overhead_p50_ms"] == 5.0
    assert summary["median_overhead_p95_ms"] == 6.0
    assert summary["total_gateway_errors"] == 1


def test_machine_spec_and_markdown_rendering() -> None:
    spec = collect_machine_spec()
    assert spec["os"]
    assert spec["python"]
    assert spec["docker_desktop"] in {"yes", "no"}
    assert "fastapi" in spec["packages"]

    ns_run = ModeComparison(
        direct=summarize_latencies([1.0, 2.0], 0, 1.0),
        gateway=summarize_latencies([4.0, 6.0], 0, 1.0),
        overhead_p50_ms=3.5,
        overhead_p95_ms=4.0,
    )
    st_run = ModeComparison(
        direct=summarize_latencies([1.0, 20.0], 0, 1.0),
        gateway=summarize_latencies([4.0, 10.0], 0, 1.0),
        overhead_p50_ms=3.0,
        overhead_p95_ms=-10.0,
    )
    report = {
        "benchmark": "week1_baseline_overhead",
        "timestamp_utc": "2026-12-04T09:00:00+00:00",
        "config": {
            "warmup_seconds": 60,
            "runs": 3,
            "run_seconds_per_target": 10,
            "concurrency": 20,
        },
        "machine_spec": spec,
        "non_streaming": {"summary": summarize_three_runs([ns_run])},
        "streaming_ttfc": {"summary": summarize_three_runs([st_run])},
    }
    md = render_markdown_summary(report, comparison_reports=[report])
    assert "Week 1 Baseline Overhead Benchmark" in md
    assert "Median Results (3 Runs)" in md
    assert "Methodology and caveats" in md
    assert "Configuration Comparison (All Runs)" in md
    assert "not meaningful (measurement noise)" in md
    assert "-10.000" not in md
    assert "Non-streaming" in md
    assert "Streaming (TTFC)" in md
    assert "Docker Desktop:" in md


async def test_run_benchmark_requires_auth_env() -> None:
    with pytest.raises(RuntimeError, match="GATEWAY_API_KEY or ADMIN_TOKEN"):
        await run_benchmark(
            gateway_url="http://gateway.test",
            mock_url="http://mock.test",
            admin_token=None,
            api_key=None,
            warmup_seconds=0.0,
            run_seconds=0.1,
            runs=1,
            concurrency=1,
        )


async def test_run_benchmark_executes_against_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls = 0
    deleted_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal created_calls, deleted_calls
        path = request.url.path
        if path == "/healthz":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/admin/keys" and request.method == "POST":
            created_calls += 1
            return httpx.Response(
                201,
                json={"id": "key-123", "key": "gw_live_bench_test_secret"},
            )
        if path == "/admin/keys/key-123" and request.method == "DELETE":
            deleted_calls += 1
            return httpx.Response(200, json={"id": "key-123", "is_active": False})
        if path == "/v1/chat/completions":
            payload: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            if request.url.host == "gateway.test":
                assert request.headers.get("authorization") == "Bearer gw_live_bench_test_secret"
                assert request.headers.get("x-gw-cache") == "bypass"
            if payload.get("stream"):
                sse = (
                    b'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
                    b'"model":"mock-small","choices":[{"index":0,"delta":{"content":"hi"},'
                    b'"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse,
                )
            return httpx.Response(
                200,
                json={
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "mock-small",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hi"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                },
            )
        return httpx.Response(404)

    orig_async_client = httpx.AsyncClient

    def patched_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr("bench.baseline_overhead.httpx.AsyncClient", patched_async_client)

    report = await run_benchmark(
        gateway_url="http://gateway.test",
        mock_url="http://mock.test",
        admin_token="bench-admin-secret",
        api_key=None,
        warmup_seconds=0.05,
        run_seconds=0.05,
        runs=1,
        concurrency=2,
    )

    assert created_calls == 1
    assert deleted_calls == 1
    assert report["config"]["key_source"] == "admin_endpoint"
    assert report["non_streaming"]["summary"]["runs"] == 1
    assert report["non_streaming"]["summary"]["total_direct_errors"] == 0
    assert report["non_streaming"]["summary"]["total_gateway_errors"] == 0
    assert report["streaming_ttfc"]["summary"]["runs"] == 1
    assert report["streaming_ttfc"]["summary"]["total_gateway_errors"] == 0

