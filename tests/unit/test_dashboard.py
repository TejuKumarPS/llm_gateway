"""Unit tests validating S22 Grafana dashboard JSON, Prometheus alerts, and metric names."""

import json
import re
from pathlib import Path

import yaml

from app.metrics import GatewayMetrics

_METRIC_NAME_RE = re.compile(r"\bgw_[a-z0-9_]+\b")


def _known_prometheus_metric_bases() -> set[str]:
    """Return every metric family name registered on `GatewayMetrics`."""
    metrics = GatewayMetrics()
    return {mf.name for mf in metrics.registry.collect()}


def _strip_prom_suffix(name: str) -> str:
    for suffix in ("_bucket", "_count", "_sum", "_total"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def test_grafana_dashboard_parses_and_uses_only_defined_metrics() -> None:
    dash_path = Path("deploy/grafana/dashboards/llm_gateway.json")
    dashboard = json.loads(dash_path.read_text(encoding="utf-8"))

    panels = dashboard["panels"]
    assert len(panels) == 13

    titles = [p["title"] for p in panels]
    for expected in (
        "Requests/s by status",
        "Request duration (p50 / p95 / p99)",
        "Cache hit ratio (HIT-EXACT, HIT-SEMANTIC, MISS, BYPASS)",
        "Gateway overhead (p50 / p95)",
        "Tokens/s and cost/s",
        "429 rate",
        "Upstream errors by type",
        "Retries and retry budget exhausted",
        "Fallbacks by reason (401/403/404 highlighted)",
        "Circuit state per provider and model",
        "Circuit transitions and skips",
        "Log writer dropped and failed writes",
        "Routed requests by tier",
    ):
        assert expected in titles

    known_bases = _known_prometheus_metric_bases()
    referenced_metrics: set[str] = set()
    for panel in panels:
        targets = panel.get("targets", [])
        assert targets, f"Panel {panel['title']!r} has no query targets"
        for target in targets:
            expr = target["expr"]
            found = _METRIC_NAME_RE.findall(expr)
            assert found, f"Query {expr!r} references no gw_* metric"
            for m in found:
                referenced_metrics.add(m)
                base = _strip_prom_suffix(m)
                assert base in known_bases, f"Unknown metric {m!r} in panel {panel['title']!r}"

    assert "gw_requests_total" in referenced_metrics
    assert "gw_circuit_state" in referenced_metrics
    assert "gw_routed_total" in referenced_metrics


def test_prometheus_alert_rules_use_only_defined_metrics() -> None:
    alerts_path = Path("deploy/prometheus/alerts.yml")
    data = yaml.safe_load(alerts_path.read_text(encoding="utf-8"))
    rules = [r for grp in data["groups"] for r in grp["rules"]]
    alert_names = {r["alert"] for r in rules}
    assert alert_names == {
        "GatewayCircuitOpen",
        "GatewayFallbackMisconfig4xx",
        "GatewayDroppedLogs",
        "GatewayHigh5xxRate",
    }

    known_bases = _known_prometheus_metric_bases()
    for rule in rules:
        found = _METRIC_NAME_RE.findall(rule["expr"])
        assert found
        for m in found:
            assert _strip_prom_suffix(m) in known_bases
