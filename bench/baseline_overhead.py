"""Baseline overhead benchmark: direct-to-mock vs through-gateway.

Measures non-streaming request latency and streaming time-to-first-chunk (TTFC)
against the zero-latency mock LLM server, warms up for 60 s, executes 3 measured
runs, and writes JSON + Markdown summaries to `bench/results/`.

Required environment variables:
  ADMIN_TOKEN       Used to create a temporary API key via `POST /admin/keys`
                    (or provide `GATEWAY_API_KEY` directly).
Optional environment variables:
  GATEWAY_API_KEY   Existing `gw_live_...` API key (skips admin key creation).
  GATEWAY_BASE_URL  Default: http://localhost:8000
  MOCK_BASE_URL     Default: http://localhost:8001
"""

import argparse
import asyncio
import contextlib
import importlib.metadata
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

DEFAULT_GATEWAY_URL = "http://localhost:8000"
DEFAULT_MOCK_URL = "http://localhost:8001"

_MESSAGES = [
    {"role": "system", "content": "You are a concise assistant."},
    {
        "role": "user",
        "content": "Summarize how an HTTP reverse proxy handles streaming responses.",
    },
]

_TRACKED_PACKAGES = (
    "fastapi",
    "uvicorn",
    "httpx",
    "pydantic",
    "sqlalchemy",
    "asyncpg",
    "redis",
    "tiktoken",
    "structlog",
    "openai",
)


@dataclass(slots=True)
class TargetMetrics:
    """Aggregated latency and throughput metrics for one target in one run."""

    requests: int
    errors: int
    duration_seconds: float
    rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float


@dataclass(slots=True)
class ModeComparison:
    """Direct vs gateway comparison and overhead for a single run."""

    direct: TargetMetrics
    gateway: TargetMetrics
    overhead_p50_ms: float
    overhead_p95_ms: float


def percentile(sorted_values: list[float], pct: float) -> float:
    """Compute a linearly interpolated percentile in `[0, 100]` from a sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


def summarize_latencies(
    latencies_ms: list[float],
    errors: int,
    elapsed_seconds: float,
) -> TargetMetrics:
    """Compute RPS and latency percentiles from recorded request durations."""
    ordered = sorted(latencies_ms)
    count = len(ordered)
    rps = count / elapsed_seconds if elapsed_seconds > 0 else 0.0
    return TargetMetrics(
        requests=count,
        errors=errors,
        duration_seconds=round(elapsed_seconds, 3),
        rps=round(rps, 2),
        p50_ms=round(percentile(ordered, 50.0), 3),
        p95_ms=round(percentile(ordered, 95.0), 3),
        p99_ms=round(percentile(ordered, 99.0), 3),
        mean_ms=round(statistics.fmean(ordered), 3) if ordered else 0.0,
    )


def summarize_three_runs(runs: list[ModeComparison]) -> dict[str, Any]:
    """Compute the median metrics across measured runs."""
    return {
        "runs": len(runs),
        "median_direct_p50_ms": round(
            statistics.median(r.direct.p50_ms for r in runs), 3
        ),
        "median_direct_p95_ms": round(
            statistics.median(r.direct.p95_ms for r in runs), 3
        ),
        "median_direct_rps": round(statistics.median(r.direct.rps for r in runs), 2),
        "median_gateway_p50_ms": round(
            statistics.median(r.gateway.p50_ms for r in runs), 3
        ),
        "median_gateway_p95_ms": round(
            statistics.median(r.gateway.p95_ms for r in runs), 3
        ),
        "median_gateway_rps": round(statistics.median(r.gateway.rps for r in runs), 2),
        "median_overhead_p50_ms": round(
            statistics.median(r.overhead_p50_ms for r in runs), 3
        ),
        "median_overhead_p95_ms": round(
            statistics.median(r.overhead_p95_ms for r in runs), 3
        ),
        "total_direct_errors": sum(r.direct.errors for r in runs),
        "total_gateway_errors": sum(r.gateway.errors for r in runs),
    }


def _detect_cpu_and_ram() -> dict[str, Any]:
    """Best-effort detection of CPU model, core counts, and total physical RAM."""
    info: dict[str, Any] = {
        "cpu_model": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "physical_cores": None,
        "ram_gb": None,
    }
    system = platform.system()
    if system == "Windows":
        try:
            proc_out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name, NumberOfCores) | ConvertTo-Json",  # noqa: E501
                ],
                text=True,
                timeout=5,
            )
            proc_data = json.loads(proc_out)
            if isinstance(proc_data, dict):
                if proc_data.get("Name"):
                    info["cpu_model"] = str(proc_data["Name"]).strip()
                if proc_data.get("NumberOfCores"):
                    info["physical_cores"] = int(proc_data["NumberOfCores"])
            ram_out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ],
                text=True,
                timeout=5,
            ).strip()
            if ram_out.isdigit():
                info["ram_gb"] = round(int(ram_out) / (1024**3), 2)
        except Exception:
            pass
    elif system == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
            for line in cpuinfo.splitlines():
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
            for line in meminfo.splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram_gb"] = round(kb / (1024**2), 2)
                    break
        except Exception:
            pass
    return info


def _detect_docker_desktop() -> dict[str, Any]:
    """Detect whether Docker Desktop is active and report its allocated resources."""
    if shutil.which("docker") is None:
        return {"docker_desktop": "no", "docker_os": None}
    try:
        out = subprocess.check_output(
            ["docker", "info", "--format", "{{.OperatingSystem}}|{{.NCPU}}|{{.MemTotal}}"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        os_name, ncpu, mem_bytes = out.split("|", 2)
        is_desktop = "yes" if "docker desktop" in os_name.lower() else "no"
        return {
            "docker_desktop": is_desktop,
            "docker_os": os_name,
            "docker_cpus": int(ncpu) if ncpu.isdigit() else None,
            "docker_ram_gb": round(int(mem_bytes) / (1024**3), 2) if mem_bytes.isdigit() else None,
        }
    except Exception:
        return {"docker_desktop": "no", "docker_os": None}


def collect_machine_spec() -> dict[str, Any]:
    """Collect OS, hardware, Docker Desktop, and Python package versions."""
    packages: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = "not-installed"

    hw = _detect_cpu_and_ram()
    docker_info = _detect_docker_desktop()
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        **hw,
        **docker_info,
        "packages": packages,
    }


async def _send_non_streaming(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> float:
    start = time.perf_counter()
    resp = await client.post(url, json=payload, headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
    _ = resp.content
    return (time.perf_counter() - start) * 1000.0


async def _send_streaming_ttfc(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> float:
    start = time.perf_counter()
    ttfc_ms: float | None = None
    async with client.stream("POST", url, json=payload, headers=headers) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            raise RuntimeError(f"HTTP {resp.status_code}: {body.decode(errors='replace')[:200]}")
        async for chunk in resp.aiter_bytes():
            if chunk and ttfc_ms is None:
                ttfc_ms = (time.perf_counter() - start) * 1000.0
    if ttfc_ms is None:
        raise RuntimeError("Stream completed without yielding any bytes")
    return ttfc_ms


async def _run_timed_load(
    client: httpx.AsyncClient,
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    stream: bool,
    concurrency: int,
    duration_seconds: float,
) -> TargetMetrics:
    """Execute concurrent requests for `duration_seconds` and return summary metrics."""
    latencies: list[float] = []
    errors = 0
    deadline = time.perf_counter() + duration_seconds
    sender = _send_streaming_ttfc if stream else _send_non_streaming

    async def worker() -> None:
        nonlocal errors
        while time.perf_counter() < deadline:
            try:
                elapsed_ms = await sender(client, url, headers, payload)
                latencies.append(elapsed_ms)
            except Exception:
                errors += 1

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - start
    return summarize_latencies(latencies, errors, elapsed)


async def _warmup(
    client: httpx.AsyncClient,
    *,
    mock_url: str,
    gateway_url: str,
    api_key: str,
    concurrency: int,
    warmup_seconds: float,
    bypass_cache: bool = True,
) -> None:
    """Warm up both mock and gateway across non-streaming and streaming workloads."""
    if warmup_seconds <= 0:
        return

    gw_headers = {"Authorization": f"Bearer {api_key}"}
    if bypass_cache:
        gw_headers["X-GW-Cache"] = "bypass"
    direct_non_stream = {
        "model": "mock-small",
        "messages": _MESSAGES,
        "temperature": 0.0,
        "max_tokens": 32,
        "stream": False,
    }
    gw_non_stream = {**direct_non_stream, "model": "fast"}
    direct_stream = {**direct_non_stream, "stream": True}
    gw_stream = {**gw_non_stream, "stream": True}

    targets = [
        (f"{mock_url}/v1/chat/completions", {}, direct_non_stream, False),
        (f"{gateway_url}/v1/chat/completions", gw_headers, gw_non_stream, False),
        (f"{mock_url}/v1/chat/completions", {}, direct_stream, True),
        (f"{gateway_url}/v1/chat/completions", gw_headers, gw_stream, True),
    ]

    deadline = time.perf_counter() + warmup_seconds

    async def worker(worker_idx: int) -> None:
        step = worker_idx
        while time.perf_counter() < deadline:
            url, hdrs, body, is_stream = targets[step % len(targets)]
            step += 1
            try:
                if is_stream:
                    await _send_streaming_ttfc(client, url, hdrs, body)
                else:
                    await _send_non_streaming(client, url, hdrs, body)
            except Exception:
                pass

    await asyncio.gather(*(worker(i) for i in range(concurrency)))


async def _create_temp_api_key(
    client: httpx.AsyncClient,
    gateway_url: str,
    admin_token: str,
) -> tuple[str, str]:
    """Create a high-limit temporary API key via `/admin/keys` and return `(key_id, raw_key)`."""
    resp = await client.post(
        f"{gateway_url}/admin/keys",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={
            "name": f"bench-s09-{int(time.time())}",
            "rpm_limit": 1_000_000,
            "tpm_limit": 100_000_000,
        },
    )
    if resp.status_code != 201:
        raise RuntimeError(
            f"Failed to create benchmark API key via /admin/keys: "
            f"HTTP {resp.status_code} {resp.text[:200]}"
        )
    data = resp.json()
    return str(data["id"]), str(data["key"])


async def _revoke_temp_api_key(
    client: httpx.AsyncClient,
    gateway_url: str,
    admin_token: str,
    key_id: str,
) -> None:
    """Best-effort cleanup of the temporary benchmark API key."""
    with contextlib.suppress(Exception):
        await client.delete(
            f"{gateway_url}/admin/keys/{key_id}",
            headers={"Authorization": f"Bearer {admin_token}"},
        )


async def run_benchmark(
    *,
    gateway_url: str,
    mock_url: str,
    admin_token: str | None,
    api_key: str | None,
    warmup_seconds: float,
    run_seconds: float,
    runs: int,
    concurrency: int,
    bypass_cache: bool = True,
) -> dict[str, Any]:
    """Execute warmup + measured runs and return the complete JSON-serializable report."""
    if not api_key and not admin_token:
        raise RuntimeError(
            "Set GATEWAY_API_KEY or ADMIN_TOKEN in the environment before running the benchmark."
        )

    limits = httpx.Limits(
        max_connections=max(100, concurrency * 2),
        max_keepalive_connections=max(50, concurrency * 2),
    )
    timeout = httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=10.0)

    created_key_id: str | None = None
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        # Preflight health checks
        for name, base in (("mock-llm", mock_url), ("gateway", gateway_url)):
            health = await client.get(f"{base}/healthz")
            if health.status_code != 200:
                raise RuntimeError(f"{name} healthz returned {health.status_code}")

        resolved_key = api_key
        if not resolved_key:
            assert admin_token is not None
            created_key_id, resolved_key = await _create_temp_api_key(
                client, gateway_url, admin_token
            )

        try:
            gw_headers = {"Authorization": f"Bearer {resolved_key}"}
            if bypass_cache:
                gw_headers["X-GW-Cache"] = "bypass"
            base_payload = {
                "messages": _MESSAGES,
                "temperature": 0.0,
                "max_tokens": 32,
            }
            direct_non_stream = {**base_payload, "model": "mock-small", "stream": False}
            gw_non_stream = {**base_payload, "model": "fast", "stream": False}
            direct_stream = {**base_payload, "model": "mock-small", "stream": True}
            gw_stream = {**base_payload, "model": "fast", "stream": True}

            print(
                f"Warming up for {warmup_seconds:.0f}s at concurrency={concurrency}...",
                flush=True,
            )
            await _warmup(
                client,
                mock_url=mock_url,
                gateway_url=gateway_url,
                api_key=resolved_key,
                concurrency=concurrency,
                warmup_seconds=warmup_seconds,
                bypass_cache=bypass_cache,
            )

            non_stream_runs: list[ModeComparison] = []
            stream_runs: list[ModeComparison] = []

            for run_idx in range(1, runs + 1):
                print(f"Run {run_idx}/{runs}: non-streaming direct vs gateway...", flush=True)
                ns_direct = await _run_timed_load(
                    client,
                    url=f"{mock_url}/v1/chat/completions",
                    headers={},
                    payload=direct_non_stream,
                    stream=False,
                    concurrency=concurrency,
                    duration_seconds=run_seconds,
                )
                ns_gateway = await _run_timed_load(
                    client,
                    url=f"{gateway_url}/v1/chat/completions",
                    headers=gw_headers,
                    payload=gw_non_stream,
                    stream=False,
                    concurrency=concurrency,
                    duration_seconds=run_seconds,
                )
                non_stream_runs.append(
                    ModeComparison(
                        direct=ns_direct,
                        gateway=ns_gateway,
                        overhead_p50_ms=round(ns_gateway.p50_ms - ns_direct.p50_ms, 3),
                        overhead_p95_ms=round(ns_gateway.p95_ms - ns_direct.p95_ms, 3),
                    )
                )

                print(f"Run {run_idx}/{runs}: streaming TTFC direct vs gateway...", flush=True)
                st_direct = await _run_timed_load(
                    client,
                    url=f"{mock_url}/v1/chat/completions",
                    headers={},
                    payload=direct_stream,
                    stream=True,
                    concurrency=concurrency,
                    duration_seconds=run_seconds,
                )
                st_gateway = await _run_timed_load(
                    client,
                    url=f"{gateway_url}/v1/chat/completions",
                    headers=gw_headers,
                    payload=gw_stream,
                    stream=True,
                    concurrency=concurrency,
                    duration_seconds=run_seconds,
                )
                stream_runs.append(
                    ModeComparison(
                        direct=st_direct,
                        gateway=st_gateway,
                        overhead_p50_ms=round(st_gateway.p50_ms - st_direct.p50_ms, 3),
                        overhead_p95_ms=round(st_gateway.p95_ms - st_direct.p95_ms, 3),
                    )
                )
        finally:
            if created_key_id is not None and admin_token is not None:
                await _revoke_temp_api_key(client, gateway_url, admin_token, created_key_id)

    return {
        "benchmark": "week1_baseline_overhead",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "config": {
            "gateway_url": gateway_url,
            "mock_url": mock_url,
            "mock_latency_ms": 0,
            "mock_token_delay_ms": 0,
            "warmup_seconds": warmup_seconds,
            "run_seconds_per_target": run_seconds,
            "runs": runs,
            "concurrency": concurrency,
            "bypass_cache": bypass_cache,
            "key_source": "admin_endpoint" if created_key_id is not None else "env_api_key",
        },
        "machine_spec": collect_machine_spec(),
        "non_streaming": {
            "summary": summarize_three_runs(non_stream_runs),
            "runs": [asdict(r) for r in non_stream_runs],
        },
        "streaming_ttfc": {
            "summary": summarize_three_runs(stream_runs),
            "runs": [asdict(r) for r in stream_runs],
        },
    }


def _format_overhead_cell(overhead_ms: float) -> str:
    """Format an overhead table cell, marking negative noise differences."""
    if overhead_ms < 0:
        return "not meaningful (measurement noise)"
    return f"{overhead_ms:.3f}"


def _format_overhead_prose(overhead_ms: float) -> str:
    """Format an overhead value for prose, marking negative noise differences."""
    if overhead_ms < 0:
        return "not meaningful (measurement noise)"
    return f"**{overhead_ms:.3f} ms**"


def render_comparison_section(reports: list[dict[str, Any]]) -> str:
    """Render a side-by-side comparison table across multiple benchmark JSON reports."""
    lines = [
        "## Configuration Comparison (All Runs)",
        "",
        "| Config | Mode | Direct p50 (ms) | Gateway p50 (ms) | Overhead p50 (ms) | "
        "Direct p95 (ms) | Gateway p95 (ms) | Overhead p95 (ms) | Direct req/s | Gateway req/s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        cfg = report["config"]
        label = f"c={cfg['concurrency']}, {cfg['run_seconds_per_target']:g}s x {cfg['runs']}"
        for mode_key, mode_label in (
            ("non_streaming", "Non-streaming"),
            ("streaming_ttfc", "Streaming (TTFC)"),
        ):
            s = report[mode_key]["summary"]
            lines.append(
                f"| {label} | {mode_label} | {s['median_direct_p50_ms']:.3f} | "
                f"{s['median_gateway_p50_ms']:.3f} | "
                f"{_format_overhead_cell(s['median_overhead_p50_ms'])} | "
                f"{s['median_direct_p95_ms']:.3f} | {s['median_gateway_p95_ms']:.3f} | "
                f"{_format_overhead_cell(s['median_overhead_p95_ms'])} | "
                f"{s['median_direct_rps']:.2f} | {s['median_gateway_rps']:.2f} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_markdown_summary(
    report: dict[str, Any],
    comparison_reports: list[dict[str, Any]] | None = None,
) -> str:
    """Format a concise Markdown summary from a completed benchmark JSON report."""
    spec = report["machine_spec"]
    cfg = report["config"]
    ns = report["non_streaming"]["summary"]
    st = report["streaming_ttfc"]["summary"]
    pkgs = spec.get("packages", {})

    lines = [
        "# Week 1 Baseline Overhead Benchmark (S09)",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Configuration:** {cfg['warmup_seconds']:g}s warmup, {cfg['runs']} measured runs "
        f"({cfg['run_seconds_per_target']:g}s per target/mode), concurrency={cfg['concurrency']}, "
        "`MOCK_LATENCY_MS=0`, `MOCK_TOKEN_DELAY_MS=0`, auth via real API key",
        "",
        f"## Median Results ({cfg['runs']} Runs)",
        "",
        "| Mode | Direct p50 (ms) | Gateway p50 (ms) | Overhead p50 (ms) | "
        "Direct p95 (ms) | Gateway p95 (ms) | Overhead p95 (ms) | Direct req/s | Gateway req/s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Non-streaming | {ns['median_direct_p50_ms']:.3f} | "
        f"{ns['median_gateway_p50_ms']:.3f} | "
        f"{_format_overhead_cell(ns['median_overhead_p50_ms'])} | "
        f"{ns['median_direct_p95_ms']:.3f} | {ns['median_gateway_p95_ms']:.3f} | "
        f"{_format_overhead_cell(ns['median_overhead_p95_ms'])} | "
        f"{ns['median_direct_rps']:.2f} | {ns['median_gateway_rps']:.2f} |",
        f"| Streaming (TTFC) | {st['median_direct_p50_ms']:.3f} | "
        f"{st['median_gateway_p50_ms']:.3f} | "
        f"{_format_overhead_cell(st['median_overhead_p50_ms'])} | "
        f"{st['median_direct_p95_ms']:.3f} | {st['median_gateway_p95_ms']:.3f} | "
        f"{_format_overhead_cell(st['median_overhead_p95_ms'])} | "
        f"{st['median_direct_rps']:.2f} | {st['median_gateway_rps']:.2f} |",
        "",
        f"- **Errors:** non-streaming direct={ns['total_direct_errors']}, "
        f"gateway={ns['total_gateway_errors']}; streaming direct={st['total_direct_errors']}, "
        f"gateway={st['total_gateway_errors']}",
        "",
        "## Methodology and caveats",
        "",
        "- Load generator and system under test share one Windows laptop via "
        "Docker Desktop/WSL2, adding local virtualization and loopback scheduling noise.",
        f"- Measured with {cfg['concurrency']} concurrent clients, "
        f"{cfg['run_seconds_per_target']:g} s measured runs per target/mode "
        f"(after {cfg['warmup_seconds']:g} s warmup), against one Uvicorn worker.",
        "- Streaming and non-streaming throughput (`req/s`) are not comparable: "
        "streaming holds connections open across all SSE chunks and reports time-to-first-chunk "
        "(TTFC) latency, whereas throughput reflects full-stream completion rate.",
        "- Any gateway-minus-direct difference where gateway p50 or p95 is lower than direct "
        "is marked `not meaningful (measurement noise)` and never presented as negative overhead.",
        "",
        "## Spec Target Comparison (Section 7)",
        "",
        "- Non-streaming overhead p50 target <= 5 ms: "
        f"measured {_format_overhead_prose(ns['median_overhead_p50_ms'])}",
        "- Non-streaming overhead p95 target <= 15 ms: "
        f"measured {_format_overhead_prose(ns['median_overhead_p95_ms'])}",
        "- Streaming TTFB/TTFC overhead p95 target <= 20 ms: "
        f"measured {_format_overhead_prose(st['median_overhead_p95_ms'])}",
        "- Throughput target >= 300 req/s (on 2 vCPU / 4 GB): "
        f"measured **{ns['median_gateway_rps']:.2f} req/s** (non-streaming)",
        "",
    ]
    if comparison_reports:
        lines.append(render_comparison_section(comparison_reports))

    lines.extend(
        [
            "## Machine Spec & Versions",
            "",
            f"- **OS:** {spec.get('os')}",
            f"- **CPU:** {spec.get('cpu_model')} "
            f"(physical={spec.get('physical_cores')}, logical={spec.get('logical_cpus')})",
            f"- **RAM:** {spec.get('ram_gb')} GB",
            f"- **Docker Desktop:** {spec.get('docker_desktop')} "
            f"(docker_cpus={spec.get('docker_cpus')}, docker_ram_gb={spec.get('docker_ram_gb')})",
            f"- **Python:** {spec.get('python')}",
            "- **Key packages:** " + ", ".join(f"{name}={ver}" for name, ver in pkgs.items()),
            "",
        ]
    )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Week 1 baseline overhead benchmark.")
    parser.add_argument(
        "--gateway-url",
        default=os.environ.get("GATEWAY_BASE_URL", DEFAULT_GATEWAY_URL),
    )
    parser.add_argument("--mock-url", default=os.environ.get("MOCK_BASE_URL", DEFAULT_MOCK_URL))
    parser.add_argument("--warmup-seconds", type=float, default=60.0)
    parser.add_argument("--run-seconds", type=float, default=10.0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("bench/results/week1_baseline.json"),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("bench/results/week1_baseline.md"),
    )
    parser.add_argument(
        "--bypass-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send 'X-GW-Cache: bypass' on gateway benchmark requests (default: True).",
    )
    parser.add_argument(
        "--rerender-from",
        type=Path,
        default=None,
        help="Re-render Markdown from an existing JSON result without rerunning the benchmark.",
    )
    parser.add_argument(
        "--compare-json",
        type=Path,
        nargs="*",
        default=None,
        help="Optional list of JSON result files to include in the comparison table.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for the Week 1 baseline benchmark."""
    load_dotenv(override=False)
    args = _parse_args()

    if args.rerender_from is not None:
        report = json.loads(args.rerender_from.read_text(encoding="utf-8"))
        comparison_reports = (
            [json.loads(p.read_text(encoding="utf-8")) for p in args.compare_json]
            if args.compare_json
            else None
        )
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(
            render_markdown_summary(report, comparison_reports=comparison_reports),
            encoding="utf-8",
        )
        print(f"Re-rendered {args.out_md} from {args.rerender_from}")
        return

    admin_token = os.environ.get("ADMIN_TOKEN")
    api_key = os.environ.get("GATEWAY_API_KEY")

    report = asyncio.run(
        run_benchmark(
            gateway_url=args.gateway_url,
            mock_url=args.mock_url,
            admin_token=admin_token,
            api_key=api_key,
            warmup_seconds=args.warmup_seconds,
            run_seconds=args.run_seconds,
            runs=args.runs,
            concurrency=args.concurrency,
            bypass_cache=args.bypass_cache,
        )
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    comparison_reports = (
        [json.loads(p.read_text(encoding="utf-8")) for p in args.compare_json]
        if args.compare_json
        else None
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(
        render_markdown_summary(report, comparison_reports=comparison_reports),
        encoding="utf-8",
    )
    print(f"Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
