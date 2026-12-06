"""S16 semantic cache threshold sweep, candidate CSV export, and human-label evaluator."""

import argparse
import asyncio
import csv
import importlib.metadata
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.pipeline.semantic_cache import SentenceTransformerEmbedder
from app.pipeline.semantic_guard import check_semantic_guard
from bench.baseline_overhead import collect_machine_spec
from bench.download_dolly import DATASET_LICENSE, REPO_ID
from bench.hard_seed_pairs import HARD_OUT_OF_SCOPE_TRICKY_PAIRS
from mock_llm.config import MockSettings
from mock_llm.main import create_app as create_mock_app

DEFAULT_PAIRS_PATH = Path("bench/scratch/labelled_pairs.jsonl")
DEFAULT_WORKLOAD_PATH = Path("bench/scratch/dolly_workload_2000.jsonl")
DEFAULT_RESULTS_DIR = Path("bench/results")
DEFAULT_CANDIDATES_CSV = Path("bench/scratch/semantic_candidates_to_label.csv")
THRESHOLDS: tuple[float, ...] = tuple(round(0.80 + 0.02 * i, 2) for i in range(10))

_ML_PACKAGES = (
    "sentence-transformers",
    "torch",
    "transformers",
    "numpy",
    "huggingface-hub",
    "tiktoken",
    "redis",
)

_TRUE_LABELS = frozenset({"correct", "1", "yes", "true", "c", "y"})
_FALSE_LABELS = frozenset({"incorrect", "0", "no", "false", "i", "n"})


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval `(low, high)` in `[0.0, 1.0]`."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


@dataclass(slots=True)
class ThresholdRow:
    """Paraphrase hit rate and near-miss wrong-hit rate at a single threshold."""

    threshold: float
    paraphrase_hits: int
    paraphrase_total: int
    paraphrase_hit_rate: float
    paraphrase_ci_95: tuple[float, float]
    near_miss_wrong_hits: int
    near_miss_total: int
    near_miss_wrong_hit_rate: float
    near_miss_ci_95: tuple[float, float]


def evaluate_thresholds(
    scored_pairs: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> list[ThresholdRow]:
    """Compute hit rates, wrong-hit rates, counts, and 95% Wilson CIs across thresholds."""
    paraphrases = [p for p in scored_pairs if p["label"] == "paraphrase"]
    near_misses = [p for p in scored_pairs if p["label"] == "near_miss"]
    p_total = len(paraphrases)
    n_total = len(near_misses)

    rows: list[ThresholdRow] = []
    for thresh in thresholds:
        p_hits = sum(1 for p in paraphrases if float(p["similarity"]) >= thresh)
        n_wrong = sum(1 for p in near_misses if float(p["similarity"]) >= thresh)
        rows.append(
            ThresholdRow(
                threshold=thresh,
                paraphrase_hits=p_hits,
                paraphrase_total=p_total,
                paraphrase_hit_rate=round(p_hits / p_total, 4) if p_total else 0.0,
                paraphrase_ci_95=wilson_ci_95(p_hits, p_total),
                near_miss_wrong_hits=n_wrong,
                near_miss_total=n_total,
                near_miss_wrong_hit_rate=round(n_wrong / n_total, 4) if n_total else 0.0,
                near_miss_ci_95=wilson_ci_95(n_wrong, n_total),
            )
        )
    return rows


def evaluate_thresholds_with_guard(
    scored_pairs: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = THRESHOLDS,
    latency_iterations: int = 40,
) -> dict[str, Any]:
    """Evaluate thresholds WITHOUT and WITH SemanticGuard on identical pairs + guard latency."""
    base_rows = evaluate_thresholds(scored_pairs, thresholds=thresholds)

    evaluated_pairs: list[tuple[dict[str, Any], bool, str | None]] = []
    for pair in scored_pairs:
        decision = check_semantic_guard(pair["prompt_a"], pair["prompt_b"])
        evaluated_pairs.append((pair, decision.allowed, decision.reason))

    paraphrases = [item for item in evaluated_pairs if item[0]["label"] == "paraphrase"]
    near_misses = [item for item in evaluated_pairs if item[0]["label"] == "near_miss"]
    p_total = len(paraphrases)
    n_total = len(near_misses)

    min_thresh = min(thresholds) if thresholds else 0.80
    bench_pairs = [
        (p["prompt_a"], p["prompt_b"])
        for p in scored_pairs
        if float(p["similarity"]) >= min_thresh
    ]
    if not bench_pairs:
        bench_pairs = [(p["prompt_a"], p["prompt_b"]) for p in scored_pairs]

    guard_latency_us = 0.0
    if bench_pairs and latency_iterations > 0:
        # Warm-up pass for regex/module caches before timing
        for a, b in bench_pairs:
            check_semantic_guard(a, b)
        t0 = time.perf_counter_ns()
        for _ in range(latency_iterations):
            for a, b in bench_pairs:
                check_semantic_guard(a, b)
        elapsed_ns = time.perf_counter_ns() - t0
        total_calls = latency_iterations * len(bench_pairs)
        guard_latency_us = round((elapsed_ns / total_calls) / 1000.0, 2)

    combined_rows: list[dict[str, Any]] = []
    for base in base_rows:
        thresh = base.threshold
        wg_p_hits = sum(
            1 for p, allowed, _ in paraphrases if float(p["similarity"]) >= thresh and allowed
        )
        wg_n_wrong = sum(
            1 for p, allowed, _ in near_misses if float(p["similarity"]) >= thresh and allowed
        )
        rej_p = base.paraphrase_hits - wg_p_hits
        rej_n = base.near_miss_wrong_hits - wg_n_wrong

        reason_counts: dict[str, int] = {}
        for p, allowed, reason in evaluated_pairs:
            if float(p["similarity"]) >= thresh and not allowed and reason:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

        row_dict = asdict(base)
        row_dict.update(
            {
                "with_guard_paraphrase_hits": wg_p_hits,
                "with_guard_paraphrase_total": p_total,
                "with_guard_paraphrase_hit_rate": round(wg_p_hits / p_total, 4) if p_total else 0.0,
                "with_guard_paraphrase_ci_95": list(wilson_ci_95(wg_p_hits, p_total)),
                "with_guard_near_miss_wrong_hits": wg_n_wrong,
                "with_guard_near_miss_total": n_total,
                "with_guard_near_miss_wrong_hit_rate": (
                    round(wg_n_wrong / n_total, 4) if n_total else 0.0
                ),
                "with_guard_near_miss_ci_95": list(wilson_ci_95(wg_n_wrong, n_total)),
                "guard_rejected_paraphrases": rej_p,
                "guard_rejected_near_misses": rej_n,
                "guard_rejection_reasons": dict(sorted(reason_counts.items())),
            }
        )
        combined_rows.append(row_dict)

    return {
        "guard_latency_us_per_match": guard_latency_us,
        "guard_benchmarked_matches": len(bench_pairs),
        "thresholds": combined_rows,
    }


def collect_experiment_env(model_name: str) -> dict[str, Any]:
    """Combine host machine spec with ML package versions."""
    spec = collect_machine_spec()
    ml_versions: dict[str, str] = {}
    for pkg in _ML_PACKAGES:
        try:
            ml_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ml_versions[pkg] = "not-installed"
    spec["embedding_model"] = model_name
    spec["ml_packages"] = ml_versions
    return spec


def select_candidate_pairs(
    scored_pairs: list[dict[str, Any]],
    workload_prompts: list[str],
    *,
    scored_workload_pairs: list[dict[str, Any]] | None = None,
    min_candidates: int = 200,
    min_similarity: float = 0.80,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select >= 200 blind candidate match pairs across similarity >= 0.80 for human labeling."""
    del workload_prompts
    pool: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for row in list(scored_pairs) + list(scored_workload_pairs or []):
        sim = float(row["similarity"])
        key = (row["prompt_a"], row["prompt_b"])
        if key in seen_keys:
            continue
        if sim >= min_similarity:
            seen_keys.add(key)
            pool.append(row)

    # Shuffle eligible >=0.80 candidates first so paraphrases & high-sim near-misses mix cleanly
    rng = random.Random(seed)
    rng.shuffle(pool)
    if len(pool) >= min_candidates:
        return pool[: min(len(pool), 250)]

    # Top up with highest-similarity remaining pairs if fewer than min_candidates exceeded 0.80
    remaining = [
        row
        for row in list(scored_pairs) + list(scored_workload_pairs or [])
        if (row["prompt_a"], row["prompt_b"]) not in seen_keys
    ]
    remaining.sort(key=lambda r: float(r["similarity"]), reverse=True)
    for row in remaining:
        key = (row["prompt_a"], row["prompt_b"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        pool.append(row)
        if len(pool) >= min_candidates:
            break

    rng.shuffle(pool)
    return pool


async def fetch_mock_responses(
    pairs: list[dict[str, Any]],
    *,
    mock_url: str | None = None,
) -> list[tuple[str, str]]:
    """Fetch `(cached_response, fresh_response)` from `mock_llm` for each candidate pair."""
    if mock_url:
        client = httpx.AsyncClient(base_url=mock_url, timeout=15.0)
    else:
        mock_app = create_mock_app(MockSettings(output_tokens=16))
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_app),
            base_url="http://mock-llm.local",
        )

    results: list[tuple[str, str]] = []
    try:
        for row in pairs:
            r_cached = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-small",
                    "messages": [{"role": "user", "content": row["prompt_a"]}],
                    "temperature": 0.0,
                },
            )
            r_fresh = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mock-small",
                    "messages": [{"role": "user", "content": row["prompt_b"]}],
                    "temperature": 0.0,
                },
            )
            c_text = r_cached.json()["choices"][0]["message"]["content"]
            f_text = r_fresh.json()["choices"][0]["message"]["content"]
            results.append((c_text, f_text))
    finally:
        await client.aclose()
    return results


def export_candidates_csv(
    csv_path: Path,
    candidates: list[dict[str, Any]],
    mock_outputs: list[tuple[str, str]],
) -> None:
    """Write blind candidate pairs with empty `human_label` column for manual labeling."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pair_id",
        "prompt_cached",
        "prompt_query",
        "similarity_score",
        "cached_response",
        "fresh_response",
        "guard_rejections",
        "human_label",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (row, (cached_resp, fresh_resp)) in enumerate(
            zip(candidates, mock_outputs, strict=True), start=1
        ):
            decision = check_semantic_guard(row["prompt_a"], row["prompt_b"])
            writer.writerow(
                {
                    "pair_id": idx,
                    "prompt_cached": row["prompt_a"],
                    "prompt_query": row["prompt_b"],
                    "similarity_score": f"{float(row['similarity']):.6f}",
                    "cached_response": cached_resp,
                    "fresh_response": fresh_resp,
                    "guard_rejections": "" if decision.allowed else (decision.reason or ""),
                    "human_label": "",
                }
            )


def parse_human_label(raw: str | None) -> bool | None:
    """Parse `correct`/`incorrect` label string into True/False, or None if unlabelled."""
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if cleaned in _TRUE_LABELS:
        return True
    if cleaned in _FALSE_LABELS:
        return False
    raise ValueError(
        f"Unrecognized human_label {raw!r}; expected 'correct' or 'incorrect'."
    )


def evaluate_labeled_csv(
    csv_path: Path,
    *,
    sweep_json_path: Path | None = None,
    thresholds: tuple[float, ...] = THRESHOLDS,
) -> dict[str, Any]:
    """Read human labels back from CSV and compute precision without and with SemanticGuard."""
    labeled_rows: list[tuple[float, bool, bool]] = []
    total_rows = 0
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total_rows += 1
            verdict = parse_human_label(row.get("human_label"))
            if verdict is not None:
                if "guard_rejections" in row:
                    guard_rejected = bool((row["guard_rejections"] or "").strip())
                elif row.get("prompt_cached") and row.get("prompt_query"):
                    guard_rejected = not check_semantic_guard(
                        row["prompt_cached"], row["prompt_query"]
                    ).allowed
                else:
                    guard_rejected = False
                labeled_rows.append((float(row["similarity_score"]), verdict, guard_rejected))

    if not labeled_rows:
        raise ValueError(
            f"No human labels found in {csv_path}; fill 'human_label' with "
            "'correct' or 'incorrect' before evaluating."
        )

    sweep_by_thresh: dict[float, dict[str, Any]] = {}
    if sweep_json_path is not None and sweep_json_path.exists():
        sweep_data = json.loads(sweep_json_path.read_text(encoding="utf-8"))
        for r in sweep_data.get("thresholds", []):
            sweep_by_thresh[round(float(r["threshold"]), 2)] = r

    per_threshold: list[dict[str, Any]] = []
    for thresh in thresholds:
        matched = [v for sim, v, _ in labeled_rows if sim >= thresh]
        n_matched = len(matched)
        n_correct = sum(1 for v in matched if v)
        n_incorrect = n_matched - n_correct
        prec = round(n_correct / n_matched, 4) if n_matched else None
        ci = wilson_ci_95(n_correct, n_matched) if n_matched else (0.0, 0.0)

        wg_matched = [v for sim, v, rej in labeled_rows if sim >= thresh and not rej]
        wg_n_matched = len(wg_matched)
        wg_n_correct = sum(1 for v in wg_matched if v)
        wg_n_incorrect = wg_n_matched - wg_n_correct
        wg_prec = round(wg_n_correct / wg_n_matched, 4) if wg_n_matched else None
        wg_ci = wilson_ci_95(wg_n_correct, wg_n_matched) if wg_n_matched else (0.0, 0.0)
        rejected_rows = [v for sim, v, rej in labeled_rows if sim >= thresh and rej]

        sweep_row = sweep_by_thresh.get(thresh, {})
        nm_rate = sweep_row.get("near_miss_wrong_hit_rate")
        meets_rule = (
            n_matched > 0
            and prec is not None
            and prec >= 0.90
            and nm_rate is not None
            and float(nm_rate) <= 0.03
        )
        per_threshold.append(
            {
                "threshold": thresh,
                "matched": n_matched,
                "correct": n_correct,
                "incorrect": n_incorrect,
                "precision": prec,
                "precision_ci_95": list(ci),
                "with_guard_matched": wg_n_matched,
                "with_guard_correct": wg_n_correct,
                "with_guard_incorrect": wg_n_incorrect,
                "with_guard_precision": wg_prec,
                "with_guard_precision_ci_95": list(wg_ci),
                "guard_rejected_matched": len(rejected_rows),
                "guard_rejected_correct": sum(1 for v in rejected_rows if v),
                "guard_rejected_incorrect": sum(1 for v in rejected_rows if not v),
                "near_miss_wrong_hit_rate": nm_rate,
                "with_guard_near_miss_wrong_hit_rate": sweep_row.get(
                    "with_guard_near_miss_wrong_hit_rate"
                ),
                "paraphrase_hit_rate": sweep_row.get("paraphrase_hit_rate"),
                "meets_decisions_rule": meets_rule,
            }
        )

    qualifying = [r for r in per_threshold if r["meets_decisions_rule"]]
    if qualifying:
        recommended = min(qualifying, key=lambda r: r["threshold"])["threshold"]
        rule_satisfied = True
    else:
        rule_satisfied = False
        with_nm = [
            r
            for r in per_threshold
            if r["near_miss_wrong_hit_rate"] is not None and r["matched"] > 0
        ]
        if with_nm:
            recommended = min(
                with_nm,
                key=lambda r: (
                    float(r["near_miss_wrong_hit_rate"]),
                    -(float(r["precision"] or 0.0)),
                    -(float(r["paraphrase_hit_rate"] or 0.0)),
                ),
            )["threshold"]
        else:
            with_matches = [r for r in per_threshold if r["matched"] > 0]
            recommended = (
                max(with_matches, key=lambda r: float(r["precision"] or 0.0))["threshold"]
                if with_matches
                else 0.98
            )

    return {
        "csv_path": str(csv_path),
        "total_csv_rows": total_rows,
        "labeled_rows": len(labeled_rows),
        "rule_satisfied": rule_satisfied,
        "recommended_threshold": recommended,
        "thresholds": per_threshold,
    }


def _render_sweep_markdown(report: dict[str, Any]) -> str:
    spec = report["environment"]
    lines = [
        "# Semantic Cache Threshold Sweep (S16)",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        (
            f"- **Dataset:** `{report['dataset']['repo_id']}` "
            f"(`{report['dataset']['license']}`) + curated hard pairs"
        ),
        f"- **Workload summary:** {report['workload_summary']}",
        f"- **Embedding model:** `{spec['embedding_model']}` (L2-normalized cosine similarity)",
        (
            f"- **Machine:** {spec['cpu_model']} | {spec['logical_cpus']} logical CPUs | "
            f"{spec.get('ram_gb')} GB RAM | {spec['os']}"
        ),
        (
            f"- **Libraries:** "
            f"`sentence-transformers={spec['ml_packages'].get('sentence-transformers')}`, "
            f"`torch={spec['ml_packages'].get('torch')}`, "
            f"`transformers={spec['ml_packages'].get('transformers')}`, "
            f"`numpy={spec['ml_packages'].get('numpy')}`"
        ),
        "",
        (
            f"- **Semantic Guard latency per match:** "
            f"`{report.get('guard_latency_us_per_match', 0.0):.2f} µs` "
            f"(averaged over `{report.get('guard_benchmarked_matches', 0)}` matches `>= 0.80`)"
        ),
        "",
        "## Sweep Results (`0.80` to `0.98`, step `0.02`, Without vs With Semantic Guard)",
        "",
        (
            "| Threshold | No-Guard Paraphrase Hits (95% CI) | "
            "With-Guard Paraphrase Hits (95% CI) | "
            "No-Guard Near-Miss Wrong Hits (95% CI) | "
            "With-Guard Near-Miss Wrong Hits (95% CI) |"
        ),
        "|---:|---:|---:|---:|---:|",
    ]
    for r in report["thresholds"]:
        p_pct = r["paraphrase_hit_rate"] * 100.0
        p_lo, p_hi = r["paraphrase_ci_95"][0] * 100.0, r["paraphrase_ci_95"][1] * 100.0
        wg_p_pct = r["with_guard_paraphrase_hit_rate"] * 100.0
        wg_p_lo, wg_p_hi = (
            r["with_guard_paraphrase_ci_95"][0] * 100.0,
            r["with_guard_paraphrase_ci_95"][1] * 100.0,
        )
        n_pct = r["near_miss_wrong_hit_rate"] * 100.0
        n_lo, n_hi = r["near_miss_ci_95"][0] * 100.0, r["near_miss_ci_95"][1] * 100.0
        wg_n_pct = r["with_guard_near_miss_wrong_hit_rate"] * 100.0
        wg_n_lo, wg_n_hi = (
            r["with_guard_near_miss_ci_95"][0] * 100.0,
            r["with_guard_near_miss_ci_95"][1] * 100.0,
        )
        lines.append(
            f"| {r['threshold']:.2f} | "
            f"{r['paraphrase_hits']}/{r['paraphrase_total']} "
            f"({p_pct:.1f}% [{p_lo:.1f}%, {p_hi:.1f}%]) | "
            f"{r['with_guard_paraphrase_hits']}/{r['with_guard_paraphrase_total']} "
            f"({wg_p_pct:.1f}% [{wg_p_lo:.1f}%, {wg_p_hi:.1f}%]) | "
            f"{r['near_miss_wrong_hits']}/{r['near_miss_total']} "
            f"({n_pct:.1f}% [{n_lo:.1f}%, {n_hi:.1f}%]) | "
            f"{r['with_guard_near_miss_wrong_hits']}/{r['with_guard_near_miss_total']} "
            f"({wg_n_pct:.1f}% [{wg_n_lo:.1f}%, {wg_n_hi:.1f}%]) |"
        )

    tricky_section: list[str] = []
    tricky = report.get("out_of_scope_tricky_summary")
    if tricky:
        tricky_section = [
            "",
            "## Out-of-Scope Tricky Pairs Check (10 Unmodeled Cases)",
            "",
            (
                f"- **Passed `SemanticGuard` wrongly (feature check alone):** "
                f"`{tricky['passed_guard']}/{tricky['total']}`"
                + (
                    f" (`>= 0.80` similarity & passed guard: `{tricky['hit_at_0_80']}`, "
                    f"`>= 0.92`: `{tricky['hit_at_0_92']}`)"
                    if "hit_at_0_80" in tricky
                    else ""
                )
            ),
            (
                "- These 10 cases test categories the guard was **not** designed for "
                "(implicit negation like `rarely`/`hardly`/`instead of`, lowercase units "
                "`10 mg` vs `10 g`, ambiguous dates, pronoun antecedents, and swapped subjects); "
                "all are retained in `near_miss` totals above."
            ),
        ]

    lines.extend(
        [
            *tricky_section,
            "",
            "## Limitations of this measurement",
            "",
            (
                "- **Post-hoc guard design:** `SemanticGuard` was designed after inspecting the "
                "near-miss failure categories (`antonym`, `negation`, `number`, `entity`), so "
                "guard reductions on those categories are post-hoc rather than blinded held-out "
                "validation."
            ),
            (
                "- **Partly synthetic benchmark data:** Both the paraphrase and near-miss sets "
                "combine partly synthetic, template/rule-based rewrites "
                "(`bench/workload_builder.py`) with hand-written seed pairs "
                "(`bench/hard_seed_pairs.py`) rather than real production traffic."
            ),
            (
                "- **Statistical `<= 3%` rule is not met:** Across all tested thresholds "
                "(`0.80` to `0.98`), the 95% confidence intervals on the near-miss wrong-hit rate "
                "have upper bounds above `3.0%` even with the guard enabled."
            ),
            (
                "- **Not a production wrong-hit rate; opt-in is the control:** These figures do "
                "not establish a production wrong-hit rate. The actual safety control in "
                "production is `SEMANTIC_CACHE_DEFAULT_ENABLED=false` (per-key opt-in via "
                "`semantic_cache_enabled`)."
            ),
            "",
            "## Manual Labeling Status",
            "",
            (
                f"- Candidate pairs exported for manual review "
                f"(`{report['candidates_exported']}` rows, includes `guard_rejections` column): "
                f"`{report['candidates_csv']}`"
            ),
            (
                "- `SEMANTIC_THRESHOLD` has **not** been modified yet (kept at `0.92`) "
                "pending hand-labeling of the CSV."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _fmt_prec_ci(prec: float | None, ci: list[float]) -> str:
    if prec is None:
        return "n/a"
    return f"{prec * 100.0:.1f}% [{ci[0] * 100.0:.1f}%, {ci[1] * 100.0:.1f}%]"


def _render_label_eval_markdown(eval_report: dict[str, Any]) -> str:
    lines = [
        "# Human-Labelled Semantic Precision Evaluation (S16)",
        "",
        f"- **CSV:** `{eval_report['csv_path']}` "
        f"({eval_report['labeled_rows']}/{eval_report['total_csv_rows']} rows labelled)",
        f"- **Decisions.md rule satisfied (`wrong_hit_rate <= 3%` & `precision >= 90%`):** "
        f"`{eval_report['rule_satisfied']}`",
        f"- **Recommended `SEMANTIC_THRESHOLD`:** `{eval_report['recommended_threshold']:.2f}`",
        "",
        (
            "| Threshold | No-Guard Matched | No-Guard Correct | No-Guard Incorrect | "
            "No-Guard Precision (95% CI) | With-Guard Matched | With-Guard Correct | "
            "With-Guard Incorrect | With-Guard Precision (95% CI) | Guard Rejected | Meets Rule |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in eval_report["thresholds"]:
        prec_str = _fmt_prec_ci(r["precision"], r["precision_ci_95"])
        wg_prec_str = _fmt_prec_ci(
            r.get("with_guard_precision"), r.get("with_guard_precision_ci_95", [0.0, 0.0])
        )
        lines.append(
            f"| {r['threshold']:.2f} | {r['matched']} | {r['correct']} | {r['incorrect']} | "
            f"{prec_str} | {r.get('with_guard_matched', r['matched'])} | "
            f"{r.get('with_guard_correct', r['correct'])} | "
            f"{r.get('with_guard_incorrect', r['incorrect'])} | "
            f"{wg_prec_str} | {r.get('guard_rejected_matched', 0)} | "
            f"{'yes' if r['meets_decisions_rule'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def _embed_batch_normalized(
    embedder: SentenceTransformerEmbedder, texts: list[str]
) -> dict[str, np.ndarray]:
    unique = list(dict.fromkeys(texts))
    model = embedder._model
    if model is None:
        raise RuntimeError("Embedder model not loaded")
    vecs = model.encode(unique, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    arr = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    arr = arr / norms
    return {t: arr[i] for i, t in enumerate(unique)}


def run_sweep(
    *,
    pairs_path: Path,
    workload_path: Path,
    results_dir: Path,
    candidates_csv: Path = DEFAULT_CANDIDATES_CSV,
    mock_url: str | None = None,
) -> Path:
    """Embed labelled pairs, sweep 0.80..0.98 (with/without guard), export scratch CSV + results."""
    pairs: list[dict[str, Any]] = [
        json.loads(line)
        for line in pairs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    workload_rows: list[dict[str, Any]] = []
    if workload_path.exists():
        workload_rows = [
            json.loads(line)
            for line in workload_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    embedder = SentenceTransformerEmbedder()
    embedder.load()

    all_texts = [p["prompt_a"] for p in pairs] + [p["prompt_b"] for p in pairs]
    vec_map = _embed_batch_normalized(embedder, all_texts)

    scored_pairs: list[dict[str, Any]] = []
    for p in pairs:
        sim = float(np.dot(vec_map[p["prompt_a"]], vec_map[p["prompt_b"]]))
        scored_pairs.append({**p, "similarity": round(min(1.0, max(-1.0, sim)), 6)})

    eval_summary = evaluate_thresholds_with_guard(scored_pairs)
    candidates = select_candidate_pairs(
        scored_pairs,
        [r["prompt"] for r in workload_rows],
        min_candidates=200,
        min_similarity=0.80,
    )
    mock_outputs = asyncio.run(fetch_mock_responses(candidates, mock_url=mock_url))

    results_dir.mkdir(parents=True, exist_ok=True)
    export_candidates_csv(candidates_csv, candidates, mock_outputs)

    kind_counts: dict[str, int] = {}
    for w in workload_rows:
        k = str(w.get("kind", "unknown"))
        kind_counts[k] = kind_counts.get(k, 0) + 1

    sim_lookup = {(p["prompt_a"], p["prompt_b"]): float(p["similarity"]) for p in scored_pairs}
    tricky_passed = 0
    tricky_hit_080 = 0
    tricky_hit_092 = 0
    for sp in HARD_OUT_OF_SCOPE_TRICKY_PAIRS:
        if check_semantic_guard(sp.prompt_a, sp.prompt_b).allowed:
            tricky_passed += 1
            sim = sim_lookup.get((sp.prompt_a, sp.prompt_b))
            if sim is not None:
                if sim >= 0.80:
                    tricky_hit_080 += 1
                if sim >= 0.92:
                    tricky_hit_092 += 1

    env_spec = collect_experiment_env(embedder.model_name)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {"repo_id": REPO_ID, "license": DATASET_LICENSE},
        "workload_summary": {"total": len(workload_rows), **kind_counts},
        "pairs_summary": {
            "total": len(scored_pairs),
            "paraphrase": sum(1 for p in scored_pairs if p["label"] == "paraphrase"),
            "near_miss": sum(1 for p in scored_pairs if p["label"] == "near_miss"),
        },
        "out_of_scope_tricky_summary": {
            "total": len(HARD_OUT_OF_SCOPE_TRICKY_PAIRS),
            "passed_guard": tricky_passed,
            "hit_at_0_80": tricky_hit_080,
            "hit_at_0_92": tricky_hit_092,
        },
        "candidates_exported": len(candidates),
        "candidates_csv": str(candidates_csv),
        "guard_latency_us_per_match": eval_summary["guard_latency_us_per_match"],
        "guard_benchmarked_matches": eval_summary["guard_benchmarked_matches"],
        "environment": env_spec,
        "thresholds": eval_summary["thresholds"],
    }

    json_path = results_dir / "semantic_threshold_sweep.json"
    md_path = results_dir / "semantic_threshold_sweep.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_sweep_markdown(report), encoding="utf-8")
    return json_path


def main() -> int:
    parser = argparse.ArgumentParser(description="S16 semantic threshold sweep & label eval.")
    parser.add_argument("--pairs-path", type=Path, default=DEFAULT_PAIRS_PATH)
    parser.add_argument("--workload-path", type=Path, default=DEFAULT_WORKLOAD_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--candidates-out", type=Path, default=DEFAULT_CANDIDATES_CSV)
    parser.add_argument("--mock-url", type=str, default=None)
    parser.add_argument(
        "--evaluate-labels",
        type=Path,
        default=None,
        help="Path to hand-labelled candidate CSV to compute precision per threshold.",
    )
    args = parser.parse_args()

    if args.evaluate_labels is not None:
        sweep_json = args.results_dir / "semantic_threshold_sweep.json"
        eval_report = evaluate_labeled_csv(
            args.evaluate_labels,
            sweep_json_path=sweep_json,
        )
        out_json = args.results_dir / "semantic_labels_evaluation.json"
        out_md = args.results_dir / "semantic_labels_evaluation.md"
        out_json.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
        out_md.write_text(_render_label_eval_markdown(eval_report), encoding="utf-8")
        print(
            f"Evaluated {eval_report['labeled_rows']} labels -> "
            f"recommended={eval_report['recommended_threshold']:.2f} "
            f"(rule_satisfied={eval_report['rule_satisfied']})"
        )
        return 0

    out = run_sweep(
        pairs_path=args.pairs_path,
        workload_path=args.workload_path,
        results_dir=args.results_dir,
        candidates_csv=args.candidates_out,
        mock_url=args.mock_url,
    )
    print(f"Wrote sweep report to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
