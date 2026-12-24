"""S20 outage benchmark: compare no-fallback, fallback-only, and circuit-breaker behavior.

Drives Scenarios A (30% fast 500s), B (100% fast 500s), and C (hanging primary)
against Configs 1 (no fallback), 2 (fallback only), and 3 (fallback + circuit breaker)
at concurrency 5 and 20 (3 runs x 20 s per cell at 3 s candidate timeout), plus a
separate Scenario C + Config 3 run at the default 25 s candidate timeout.

Recreates `gateway` and `mock-llm` containers cleanly using a temporary compose
override in `bench/scratch/` (or `--no-compose` for manual runs), resets circuit
state via `POST /admin/circuits/{provider}/{model}/reset` before every run, and
writes JSON + Markdown reports to `bench/results/`.
"""

import argparse
import asyncio
import contextlib
import json
import os
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from bench.baseline_overhead import collect_machine_spec, percentile

DEFAULT_GATEWAY_URL = "http://localhost:8000"
DEFAULT_COMPOSE_FILE = Path("docker-compose.yml")
DEFAULT_OVERRIDE_FILE = Path("bench/scratch/outage_compose_override.yml")

_MESSAGES = [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Summarize how circuit breakers protect fallback chains."},
]


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Upstream failure behaviour injected on primary `mock-llm`."""

    id: str
    label: str
    mock_error_rate: float
    mock_error_status_code: int
    mock_hang_seconds: float


@dataclass(frozen=True, slots=True)
class ConfigSpec:
    """Gateway routing and circuit-breaker configuration."""

    id: str
    label: str
    circuit_enabled: bool
    fallback_off_header: bool


SCENARIOS: dict[str, ScenarioSpec] = {
    "A": ScenarioSpec(
        id="A",
        label="A: 30% fast 500s",
        mock_error_rate=0.3,
        mock_error_status_code=500,
        mock_hang_seconds=0.0,
    ),
    "B": ScenarioSpec(
        id="B",
        label="B: 100% fast 500s",
        mock_error_rate=1.0,
        mock_error_status_code=500,
        mock_hang_seconds=0.0,
    ),
    "C": ScenarioSpec(
        id="C",
        label="C: Primary hangs",
        mock_error_rate=0.0,
        mock_error_status_code=500,
        mock_hang_seconds=10.0,
    ),
}

CONFIGS: dict[str, ConfigSpec] = {
    "1": ConfigSpec(
        id="1",
        label="1: No fallback",
        circuit_enabled=False,
        fallback_off_header=True,
    ),
    "2": ConfigSpec(
        id="2",
        label="2: Fallback only",
        circuit_enabled=False,
        fallback_off_header=False,
    ),
    "3": ConfigSpec(
        id="3",
        label="3: Fallback + circuit breaker",
        circuit_enabled=True,
        fallback_off_header=False,
    ),
}


@dataclass(slots=True)
class OutageRunMetrics:
    """Measured metrics for one single timed benchmark run."""

    requests: int
    successes: int
    errors: int
    success_rate: float
    duration_seconds: float
    rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    slower_than_candidate_timeout: int
    time_to_open_seconds: float | None


def summarize_run(
    latencies_ms: list[float],
    *,
    successes: int,
    errors: int,
    elapsed_seconds: float,
    candidate_timeout_seconds: float,
    time_to_open_seconds: float | None,
) -> OutageRunMetrics:
    """Compute per-run rates, percentiles, slow-request count, and open latency."""
    ordered = sorted(latencies_ms)
    total = successes + errors
    success_rate = round(successes / total, 6) if total > 0 else 0.0
    threshold_ms = candidate_timeout_seconds * 1000.0
    slower = sum(1 for val in ordered if val > threshold_ms)
    rps = total / elapsed_seconds if elapsed_seconds > 0 else 0.0
    return OutageRunMetrics(
        requests=total,
        successes=successes,
        errors=errors,
        success_rate=success_rate,
        duration_seconds=round(elapsed_seconds, 3),
        rps=round(rps, 2),
        p50_ms=round(percentile(ordered, 50.0), 3),
        p95_ms=round(percentile(ordered, 95.0), 3),
        p99_ms=round(percentile(ordered, 99.0), 3),
        slower_than_candidate_timeout=slower,
        time_to_open_seconds=(
            round(time_to_open_seconds, 3) if time_to_open_seconds is not None else None
        ),
    )


def summarize_cell_runs(
    runs: list[OutageRunMetrics],
    *,
    cell_id: str,
    scenario: str,
    scenario_label: str,
    config: str,
    config_label: str,
    concurrency: int,
    candidate_timeout_seconds: float,
    hang_seconds: float,
) -> dict[str, Any]:
    """Aggregate multiple runs of one benchmark cell using medians."""
    open_times = [r.time_to_open_seconds for r in runs if r.time_to_open_seconds is not None]
    median_open = round(statistics.median(open_times), 3) if open_times else None
    return {
        "cell_id": cell_id,
        "scenario": scenario,
        "scenario_label": scenario_label,
        "config": config,
        "config_label": config_label,
        "concurrency": concurrency,
        "candidate_timeout_seconds": candidate_timeout_seconds,
        "mock_hang_seconds": hang_seconds,
        "runs_count": len(runs),
        "median_success_rate": (
            round(statistics.median(r.success_rate for r in runs), 6) if runs else 0.0
        ),
        "median_p50_ms": round(statistics.median(r.p50_ms for r in runs), 3) if runs else 0.0,
        "median_p95_ms": round(statistics.median(r.p95_ms for r in runs), 3) if runs else 0.0,
        "median_p99_ms": round(statistics.median(r.p99_ms for r in runs), 3) if runs else 0.0,
        "median_rps": round(statistics.median(r.rps for r in runs), 2) if runs else 0.0,
        "median_slower_than_candidate_timeout": (
            round(statistics.median(r.slower_than_candidate_timeout for r in runs))
            if runs
            else 0
        ),
        "median_time_to_open_seconds": median_open,
        "circuit_opened_runs": len(open_times),
        "total_requests": sum(r.requests for r in runs),
        "total_errors": sum(r.errors for r in runs),
        "runs": [asdict(r) for r in runs],
    }


def _apply_compose_env(
    *,
    compose_file: Path,
    override_file: Path,
    circuit_enabled: bool,
    candidate_timeout_seconds: float,
    mock_error_rate: float,
    mock_error_status_code: int,
    mock_hang_seconds: float,
) -> None:
    override_file.parent.mkdir(parents=True, exist_ok=True)
    override_yaml = (
        "services:\n"
        "  gateway:\n"
        "    environment:\n"
        f'      CIRCUIT_ENABLED: "{"true" if circuit_enabled else "false"}"\n'
        f'      UPSTREAM_CANDIDATE_TIMEOUT_SECONDS: "{candidate_timeout_seconds}"\n'
        "  mock-llm:\n"
        "    environment:\n"
        f'      MOCK_ERROR_RATE: "{mock_error_rate}"\n'
        f'      MOCK_ERROR_STATUS_CODE: "{mock_error_status_code}"\n'
        f'      MOCK_HANG_SECONDS: "{mock_hang_seconds}"\n'
        '      MOCK_LATENCY_MS: "0"\n'
        '      MOCK_ERROR_SEQUENCE: ""\n'
        "  mock-llm-b:\n"
        "    environment:\n"
        '      MOCK_ERROR_RATE: "0.0"\n'
        '      MOCK_HANG_SECONDS: "0"\n'
        '      MOCK_LATENCY_MS: "0"\n'
        '      MOCK_ERROR_SEQUENCE: ""\n'
    )
    override_file.write_text(override_yaml, encoding="utf-8")
    subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(compose_file),
            "-f",
            str(override_file),
            "up",
            "-d",
            "--no-build",
            "--wait",
            "gateway",
            "mock-llm",
            "mock-llm-b",
        ],
        check=True,
    )


def _restore_compose_defaults(*, compose_file: Path, override_file: Path) -> None:
    with contextlib.suppress(OSError):
        if override_file.exists():
            override_file.unlink()
    subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(compose_file),
            "up",
            "-d",
            "--no-build",
            "--wait",
            "gateway",
            "mock-llm",
            "mock-llm-b",
        ],
        check=False,
    )


async def _wait_for_ready(
    client: httpx.AsyncClient, gateway_url: str, timeout_s: float = 45.0
) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            resp = await client.get(f"{gateway_url}/readyz", timeout=2.0)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise RuntimeError(f"Gateway at {gateway_url}/readyz did not become ready within {timeout_s}s")


async def _reset_circuits(
    client: httpx.AsyncClient, gateway_url: str, admin_token: str
) -> None:
    headers = {"Authorization": f"Bearer {admin_token}"}
    lst = await client.get(f"{gateway_url}/admin/circuits", headers=headers, timeout=5.0)
    lst.raise_for_status()
    for item in lst.json().get("circuits", []):
        provider = item["provider"]
        model = item["model"]
        res = await client.post(
            f"{gateway_url}/admin/circuits/{provider}/{model}/reset",
            headers=headers,
            timeout=5.0,
        )
        res.raise_for_status()


async def _poll_circuit_open(
    client: httpx.AsyncClient,
    gateway_url: str,
    admin_token: str,
    run_start: float,
    stop_event: asyncio.Event,
) -> float | None:
    headers = {"Authorization": f"Bearer {admin_token}"}
    while not stop_event.is_set():
        try:
            resp = await client.get(
                f"{gateway_url}/admin/circuits", headers=headers, timeout=2.0
            )
            if resp.status_code == 200:
                for item in resp.json().get("circuits", []):
                    if (
                        item.get("provider") == "mock"
                        and item.get("model") == "mock-small"
                        and item.get("state") == "open"
                    ):
                        return max(0.0, time.perf_counter() - run_start)
        except httpx.HTTPError:
            pass
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=0.15)
    return None


async def _execute_single_run(
    client: httpx.AsyncClient,
    *,
    gateway_url: str,
    api_key: str,
    admin_token: str | None,
    concurrency: int,
    duration_seconds: float,
    candidate_timeout_seconds: float,
    fallback_off: bool,
    poll_circuit: bool,
) -> OutageRunMetrics:
    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-GW-Cache": "bypass",
    }
    if fallback_off:
        headers["X-GW-Fallback"] = "off"

    payload = {
        "model": "fast",
        "messages": _MESSAGES,
        "max_tokens": 16,
        "temperature": 0.7,
        "stream": False,
    }

    latencies_ms: list[float] = []
    successes = 0
    errors = 0
    stop_poll = asyncio.Event()
    run_start = time.perf_counter()
    deadline = run_start + duration_seconds

    poll_task: asyncio.Task[float | None] | None = None
    if poll_circuit and admin_token:
        poll_task = asyncio.create_task(
            _poll_circuit_open(client, gateway_url, admin_token, run_start, stop_poll)
        )

    async def worker() -> None:
        nonlocal successes, errors
        while time.perf_counter() < deadline:
            t0 = time.perf_counter()
            try:
                resp = await client.post(
                    f"{gateway_url}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=70.0,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)
                if resp.status_code == 200:
                    successes += 1
                else:
                    errors += 1
            except httpx.HTTPError:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)
                errors += 1

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - run_start
    stop_poll.set()
    time_to_open: float | None = None
    if poll_task is not None:
        time_to_open = await poll_task

    return summarize_run(
        latencies_ms,
        successes=successes,
        errors=errors,
        elapsed_seconds=elapsed,
        candidate_timeout_seconds=candidate_timeout_seconds,
        time_to_open_seconds=time_to_open,
    )


async def _create_temp_key(
    client: httpx.AsyncClient, gateway_url: str, admin_token: str
) -> tuple[str, str]:
    resp = await client.post(
        f"{gateway_url}/admin/keys",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"name": "s20-outage-bench-temp", "rpm_limit": 0, "tpm_limit": 0},
        timeout=10.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data["id"]), str(data["key"])


async def _delete_temp_key(
    client: httpx.AsyncClient, gateway_url: str, admin_token: str, key_id: str
) -> None:
    with contextlib.suppress(httpx.HTTPError):
        await client.delete(
            f"{gateway_url}/admin/keys/{key_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
            timeout=5.0,
        )


async def run_benchmark(
    *,
    gateway_url: str,
    admin_token: str | None,
    api_key: str | None,
    compose_file: Path,
    override_file: Path,
    use_compose: bool,
    runs_per_cell: int,
    run_seconds: float,
    default_timeout_run_seconds: float,
    candidate_timeout_seconds: float,
    hang_seconds_short: float,
    hang_seconds_default: float,
    default_timeout_concurrency: int,
) -> dict[str, Any]:
    """Execute the full S20 outage benchmark matrix and return structured report JSON."""
    if not admin_token:
        raise RuntimeError("ADMIN_TOKEN is required to reset circuits and inspect /admin/circuits.")

    cells_spec: list[tuple[ScenarioSpec, ConfigSpec, int, float, float, int, float, str]] = []
    for s_id in ("A", "B", "C"):
        sc = SCENARIOS[s_id]
        hang_val = hang_seconds_short if s_id == "C" else sc.mock_hang_seconds
        for c_id in ("1", "2", "3"):
            cfg = CONFIGS[c_id]
            for conc in (5, 20):
                cells_spec.append(
                    (
                        sc,
                        cfg,
                        conc,
                        candidate_timeout_seconds,
                        hang_val,
                        runs_per_cell,
                        run_seconds,
                        f"{s_id}_cfg{c_id}_c{conc}",
                    )
                )

    # Separate cell: Scenario C + Config 3 once at default 25 s candidate timeout
    default_cell_spec = (
        SCENARIOS["C"],
        CONFIGS["3"],
        default_timeout_concurrency,
        25.0,
        hang_seconds_default,
        1,
        default_timeout_run_seconds,
        f"C_cfg3_c{default_timeout_concurrency}_default25s",
    )

    matrix_results: list[dict[str, Any]] = []
    default_25s_result: dict[str, Any] = {}
    current_compose_sig: tuple[bool, float, float, int, float] | None = None

    limits = httpx.Limits(max_connections=100, max_keepalive_connections=40)
    created_key_id: str | None = None
    active_key = api_key

    try:
        async with httpx.AsyncClient(limits=limits) as client:
            if use_compose:
                _apply_compose_env(
                    compose_file=compose_file,
                    override_file=override_file,
                    circuit_enabled=True,
                    candidate_timeout_seconds=candidate_timeout_seconds,
                    mock_error_rate=0.0,
                    mock_error_status_code=500,
                    mock_hang_seconds=0.0,
                )
                current_compose_sig = (True, candidate_timeout_seconds, 0.0, 500, 0.0)
                await _wait_for_ready(client, gateway_url)

            if not active_key:
                created_key_id, active_key = await _create_temp_key(
                    client, gateway_url, admin_token
                )

            all_specs = [(False, item) for item in cells_spec] + [(True, default_cell_spec)]
            for is_default_cell, (
                sc,
                cfg,
                conc,
                cand_timeout_s,
                hang_s,
                n_runs,
                dur_s,
                cell_id,
            ) in all_specs:
                sig = (
                    cfg.circuit_enabled,
                    cand_timeout_s,
                    sc.mock_error_rate,
                    sc.mock_error_status_code,
                    hang_s,
                )
                if sig != current_compose_sig:
                    if use_compose:
                        print(
                            f"[{cell_id}] Recreating compose env: "
                            f"CIRCUIT_ENABLED={cfg.circuit_enabled}, "
                            f"UPSTREAM_CANDIDATE_TIMEOUT_SECONDS={cand_timeout_s}, "
                            f"MOCK_ERROR_RATE={sc.mock_error_rate}, MOCK_HANG_SECONDS={hang_s}"
                        )
                        _apply_compose_env(
                            compose_file=compose_file,
                            override_file=override_file,
                            circuit_enabled=cfg.circuit_enabled,
                            candidate_timeout_seconds=cand_timeout_s,
                            mock_error_rate=sc.mock_error_rate,
                            mock_error_status_code=sc.mock_error_status_code,
                            mock_hang_seconds=hang_s,
                        )
                        await _wait_for_ready(client, gateway_url)
                    current_compose_sig = sig

                runs_out: list[OutageRunMetrics] = []
                for run_idx in range(1, n_runs + 1):
                    await _reset_circuits(client, gateway_url, admin_token)
                    # Let previous async logs/connections settle cleanly between runs
                    await asyncio.sleep(0.25)
                    metrics = await _execute_single_run(
                        client,
                        gateway_url=gateway_url,
                        api_key=active_key,
                        admin_token=admin_token,
                        concurrency=conc,
                        duration_seconds=dur_s,
                        candidate_timeout_seconds=cand_timeout_s,
                        fallback_off=cfg.fallback_off_header,
                        poll_circuit=cfg.circuit_enabled,
                    )
                    runs_out.append(metrics)
                    print(
                        f"[{cell_id}] run {run_idx}/{n_runs}: "
                        f"reqs={metrics.requests} ok={metrics.success_rate:.1%} "
                        f"p50={metrics.p50_ms:.1f}ms p95={metrics.p95_ms:.1f}ms "
                        f"p99={metrics.p99_ms:.1f}ms slow={metrics.slower_than_candidate_timeout} "
                        f"open={metrics.time_to_open_seconds}"
                    )

                cell_summary = summarize_cell_runs(
                    runs_out,
                    cell_id=cell_id,
                    scenario=sc.id,
                    scenario_label=sc.label,
                    config=cfg.id,
                    config_label=cfg.label,
                    concurrency=conc,
                    candidate_timeout_seconds=cand_timeout_s,
                    hang_seconds=hang_s,
                )
                if is_default_cell:
                    default_25s_result = cell_summary
                else:
                    matrix_results.append(cell_summary)

            if created_key_id:
                await _delete_temp_key(client, gateway_url, admin_token, created_key_id)
    finally:
        if use_compose:
            _restore_compose_defaults(compose_file=compose_file, override_file=override_file)

    return {
        "benchmark": "s20_outage_benchmark",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": {
            "gateway_url": gateway_url,
            "runs_per_cell": runs_per_cell,
            "run_seconds": run_seconds,
            "candidate_timeout_seconds": candidate_timeout_seconds,
            "hang_seconds_short": hang_seconds_short,
            "default_timeout_seconds": 25.0,
            "default_timeout_run_seconds": default_timeout_run_seconds,
            "hang_seconds_default": hang_seconds_default,
            "default_timeout_concurrency": default_timeout_concurrency,
            "bypass_cache": True,
            "secondary_latency_ms": 0,
            "use_compose": use_compose,
        },
        "machine_spec": collect_machine_spec(),
        "matrix_cells": matrix_results,
        "default_25s_cell": default_25s_result,
    }


def _fmt_open(cell: dict[str, Any]) -> str:
    if cell["config"] != "3":
        return "n/a"
    t_open = cell.get("median_time_to_open_seconds")
    opened = cell.get("circuit_opened_runs", 0)
    runs_count = cell.get("runs_count", 0)
    if t_open is None:
        return f"did not open ({opened}/{runs_count})"
    return f"{t_open:.3f} s ({opened}/{runs_count})"


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Format JSON benchmark output into Markdown tables + caveats + machine spec."""
    cfg = report["config"]
    spec = report["machine_spec"]
    pkgs = spec.get("packages", {})

    lines = [
        "# Outage & Circuit Breaker Benchmark (S20)",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Matrix Config:** "
        f"`UPSTREAM_CANDIDATE_TIMEOUT_SECONDS={cfg['candidate_timeout_seconds']}` s, "
        f"`MOCK_HANG_SECONDS={cfg['hang_seconds_short']}` s (Scenario C), "
        f"{cfg['runs_per_cell']} runs x {cfg['run_seconds']:g} s per cell (median reported), "
        "cache bypassed (`X-GW-Cache: bypass`), zero-latency healthy secondary (`mock_b`), "
        "circuit state reset before every run.",
        "",
        "## Standard Matrix (`candidate_timeout = 3 s`, 18 Cells)",
        "",
        "| Scenario | Config | Concurrency | Success Rate | p50 (ms) | p95 (ms) | p99 (ms) | "
        "Slower Than 3 s | Time to Open |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in report["matrix_cells"]:
        lines.append(
            f"| {cell['scenario_label']} | {cell['config_label']} | {cell['concurrency']} | "
            f"{cell['median_success_rate']:.2%} | {cell['median_p50_ms']:.3f} | "
            f"{cell['median_p95_ms']:.3f} | {cell['median_p99_ms']:.3f} | "
            f"{cell['median_slower_than_candidate_timeout']} | {_fmt_open(cell)} |"
        )

    d_cell = report.get("default_25s_cell")
    if d_cell:
        lines.extend(
            [
                "",
                "## Separate Default-Timeout Run "
                "(`candidate_timeout = 25 s`, Scenario C + Config 3)",
                "",
                f"- Executed **1 run** for `{cfg['default_timeout_run_seconds']:g}` s at "
                f"concurrency `{d_cell['concurrency']}` with "
                f"`UPSTREAM_CANDIDATE_TIMEOUT_SECONDS=25.0` s and "
                f"`MOCK_HANG_SECONDS={d_cell['mock_hang_seconds']:g}` s.",
                "",
                "| Scenario | Config | Concurrency | Run Duration (s) | Success Rate | "
                "p50 (ms) | p95 (ms) | p99 (ms) | Slower Than 25 s | Time to Open |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| {d_cell['scenario_label']} | {d_cell['config_label']} | "
                f"{d_cell['concurrency']} | {cfg['default_timeout_run_seconds']:g} | "
                f"{d_cell['median_success_rate']:.2%} | {d_cell['median_p50_ms']:.3f} | "
                f"{d_cell['median_p95_ms']:.3f} | {d_cell['median_p99_ms']:.3f} | "
                f"{d_cell['median_slower_than_candidate_timeout']} | {_fmt_open(d_cell)} |",
            ]
        )

    lines.extend(
        [
            "",
            "## Methodology and Caveats",
            "",
            "- **Detection cost:** Because the circuit breaker is passive (recording outcomes "
            "after each attempt finishes or times out), all requests in flight before "
            "`CIRCUIT_FAILURE_THRESHOLD=5` failures complete still wait the full candidate "
            "timeout (`3 s` in the matrix, `25 s` in the default-timeout run).",
            "- **Intermittent failures (Scenario A):** S17 in-candidate retries recover many "
            "transient `500`s before fallback is needed, so the circuit breaker adds little "
            "value unless `5` consecutive failures or `>=50%` over `20` attempts occur.",
            "- **Shared laptop environment:** Load generator, gateway, Postgres, Redis Stack, "
            "and both mock services share a single Windows laptop via Docker Desktop/WSL2; "
            "CPU and loopback scheduling contention affect tail latencies at concurrency 20.",
            "- **Synthetic mock providers:** `mock-llm` and `mock-llm-b` return fixed-size "
            "outputs with zero network jitter or real inference queue contention; results "
            "reflect gateway state-machine mechanics rather than real LLM provider behavior.",
            "- **Zero threshold tuning:** All circuit thresholds (`failure_threshold=5`, "
            "`error_rate_threshold=0.5`, `window_size=20`, `min_samples=10`, "
            "`open_seconds=30`, `probe_timeout_seconds=10`) remain untouched defaults.",
            "",
            "## Machine Spec & Versions",
            "",
            f"- **OS:** {spec.get('os')}",
            f"- **CPU:** {spec.get('cpu_model')} "
            f"(physical={spec.get('physical_cores')}, logical={spec.get('logical_cpus')})",
            f"- **RAM:** {spec.get('ram_gb')} GB",
            f"- **Docker Desktop:** {spec.get('docker_desktop')} "
            f"(docker_cpus={spec.get('docker_cpus')}, "
            f"docker_ram_gb={spec.get('docker_ram_gb')})",
            f"- **Python:** {spec.get('python')}",
            "- **Key packages:** " + ", ".join(f"{name}={ver}" for name, ver in pkgs.items()),
            "",
        ]
    )
    return "\n".join(lines)


def print_manual_steps(
    *, candidate_timeout_seconds: float, hang_seconds_short: float, hang_seconds_default: float
) -> None:
    """Print exact docker compose commands when `--print-manual-steps` is passed."""
    print(
        "# Manual recreation commands if running with --no-compose:\n"
        "# Configs 1+2 use CIRCUIT_ENABLED=false; Config 3 uses CIRCUIT_ENABLED=true.\n"
        f"#   UPSTREAM_CANDIDATE_TIMEOUT_SECONDS={candidate_timeout_seconds}\n"
        "#   Scenario A: MOCK_ERROR_RATE=0.3 MOCK_ERROR_STATUS_CODE=500 MOCK_HANG_SECONDS=0\n"
        "#   Scenario B: MOCK_ERROR_RATE=1.0 MOCK_ERROR_STATUS_CODE=500 MOCK_HANG_SECONDS=0\n"
        f"#   Scenario C (3 s): MOCK_ERROR_RATE=0.0 MOCK_HANG_SECONDS={hang_seconds_short}\n"
        "#   Scenario C (25 s): UPSTREAM_CANDIDATE_TIMEOUT_SECONDS=25.0 "
        f"MOCK_HANG_SECONDS={hang_seconds_default}\n"
        "# Before every run: POST /admin/circuits/mock/mock-small/reset\n"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run S20 outage and circuit-breaker benchmark.")
    parser.add_argument(
        "--gateway-url", default=os.environ.get("GATEWAY_BASE_URL", DEFAULT_GATEWAY_URL)
    )
    parser.add_argument("--compose-file", type=Path, default=DEFAULT_COMPOSE_FILE)
    parser.add_argument("--override-file", type=Path, default=DEFAULT_OVERRIDE_FILE)
    parser.add_argument(
        "--compose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically recreate containers via docker compose per cell (default: True).",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--run-seconds", type=float, default=20.0)
    parser.add_argument("--default-timeout-run-seconds", type=float, default=45.0)
    parser.add_argument("--candidate-timeout-seconds", type=float, default=3.0)
    parser.add_argument("--hang-seconds-short", type=float, default=10.0)
    parser.add_argument("--hang-seconds-default", type=float, default=35.0)
    parser.add_argument("--default-timeout-concurrency", type=int, default=20)
    parser.add_argument("--print-manual-steps", action="store_true")
    parser.add_argument(
        "--out-json", type=Path, default=Path("bench/results/outage_benchmark.json")
    )
    parser.add_argument(
        "--out-md", type=Path, default=Path("bench/results/outage_benchmark.md")
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for the S20 outage benchmark."""
    load_dotenv(override=False)
    args = _parse_args()
    if args.print_manual_steps:
        print_manual_steps(
            candidate_timeout_seconds=args.candidate_timeout_seconds,
            hang_seconds_short=args.hang_seconds_short,
            hang_seconds_default=args.hang_seconds_default,
        )
        return

    report = asyncio.run(
        run_benchmark(
            gateway_url=args.gateway_url,
            admin_token=os.environ.get("ADMIN_TOKEN"),
            api_key=os.environ.get("GATEWAY_API_KEY"),
            compose_file=args.compose_file,
            override_file=args.override_file,
            use_compose=args.compose,
            runs_per_cell=args.runs,
            run_seconds=args.run_seconds,
            default_timeout_run_seconds=args.default_timeout_run_seconds,
            candidate_timeout_seconds=args.candidate_timeout_seconds,
            hang_seconds_short=args.hang_seconds_short,
            hang_seconds_default=args.hang_seconds_default,
            default_timeout_concurrency=args.default_timeout_concurrency,
        )
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown_summary(report), encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
