"""Unit tests for S20 outage benchmark aggregation math and Markdown rendering."""

import pytest

from bench.outage_benchmark import (
    OutageRunMetrics,
    render_markdown_summary,
    summarize_cell_runs,
    summarize_run,
)


def test_summarize_run_counts_rates_percentiles_and_slow_threshold() -> None:
    latencies = [10.0, 20.0, 30.0, 3050.0, 3100.0]
    metrics = summarize_run(
        latencies,
        successes=4,
        errors=1,
        elapsed_seconds=5.0,
        candidate_timeout_seconds=3.0,
        time_to_open_seconds=3.125,
    )
    assert metrics.requests == 5
    assert metrics.successes == 4
    assert metrics.errors == 1
    assert metrics.success_rate == pytest.approx(0.8)
    assert metrics.rps == 1.0
    assert metrics.p50_ms == 30.0
    assert metrics.p95_ms == pytest.approx(3090.0)
    assert metrics.p99_ms == pytest.approx(3098.0)
    assert metrics.slower_than_candidate_timeout == 2
    assert metrics.time_to_open_seconds == 3.125


def test_summarize_cell_runs_uses_median_across_runs() -> None:
    r1 = OutageRunMetrics(100, 90, 10, 0.90, 20.0, 5.0, 12.0, 40.0, 80.0, 2, 3.0)
    r2 = OutageRunMetrics(110, 105, 5, 0.954545, 20.0, 5.5, 15.0, 50.0, 100.0, 4, 3.2)
    r3 = OutageRunMetrics(120, 120, 0, 1.00, 20.0, 6.0, 25.0, 70.0, 140.0, 6, None)

    summary = summarize_cell_runs(
        [r1, r2, r3],
        cell_id="C_cfg3_c5",
        scenario="C",
        scenario_label="C: Primary hangs",
        config="3",
        config_label="3: Fallback + circuit breaker",
        concurrency=5,
        candidate_timeout_seconds=3.0,
        hang_seconds=10.0,
    )
    assert summary["runs_count"] == 3
    assert summary["median_success_rate"] == pytest.approx(0.954545)
    assert summary["median_p50_ms"] == 15.0
    assert summary["median_p95_ms"] == 50.0
    assert summary["median_p99_ms"] == 100.0
    assert summary["median_slower_than_candidate_timeout"] == 4
    # Median across the two runs where circuit opened: median(3.0, 3.2) == 3.1
    assert summary["median_time_to_open_seconds"] == pytest.approx(3.1)
    assert summary["circuit_opened_runs"] == 2
    assert summary["total_requests"] == 330
    assert summary["total_errors"] == 15


def test_render_markdown_summary_formats_standard_and_default_tables() -> None:
    r = OutageRunMetrics(50, 50, 0, 1.0, 20.0, 2.5, 18.0, 3020.0, 3050.0, 5, 3.1)
    cell_std = summarize_cell_runs(
        [r],
        cell_id="C_cfg3_c5",
        scenario="C",
        scenario_label="C: Primary hangs",
        config="3",
        config_label="3: Fallback + circuit breaker",
        concurrency=5,
        candidate_timeout_seconds=3.0,
        hang_seconds=10.0,
    )
    r_def = OutageRunMetrics(100, 100, 0, 1.0, 45.0, 2.2, 22.0, 25050.0, 25080.0, 20, 25.05)
    cell_def = summarize_cell_runs(
        [r_def],
        cell_id="C_cfg3_c20_default25s",
        scenario="C",
        scenario_label="C: Primary hangs",
        config="3",
        config_label="3: Fallback + circuit breaker",
        concurrency=20,
        candidate_timeout_seconds=25.0,
        hang_seconds=35.0,
    )
    report = {
        "benchmark": "s20_outage_benchmark",
        "timestamp_utc": "2026-12-24T16:00:00+00:00",
        "config": {
            "runs_per_cell": 3,
            "run_seconds": 20.0,
            "candidate_timeout_seconds": 3.0,
            "hang_seconds_short": 10.0,
            "default_timeout_run_seconds": 45.0,
        },
        "machine_spec": {
            "os": "test-os",
            "cpu_model": "test-cpu",
            "physical_cores": 4,
            "logical_cpus": 8,
            "ram_gb": 16.0,
            "docker_desktop": "yes",
            "docker_cpus": 4,
            "docker_ram_gb": 4.0,
            "python": "3.12.0",
            "packages": {"fastapi": "0.115.0"},
        },
        "matrix_cells": [cell_std],
        "default_25s_cell": cell_def,
    }
    md = render_markdown_summary(report)
    assert "Standard Matrix (`candidate_timeout = 3 s`, 18 Cells)" in md
    assert "Separate Default-Timeout Run (`candidate_timeout = 25 s`, Scenario C + Config 3)" in md
    assert "3.100 s (1/1)" in md
    assert "25.050 s (1/1)" in md
    assert "Methodology and Caveats" in md
    assert "Machine Spec & Versions" in md
