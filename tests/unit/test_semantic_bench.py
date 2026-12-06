"""Unit tests for S16 Dolly workload builder, hard seeds, threshold sweep, and CSV eval."""

import csv
import json
from pathlib import Path

import pytest

from bench.hard_seed_pairs import (
    HARD_NEAR_MISS_PAIRS,
    HARD_OUT_OF_SCOPE_TRICKY_PAIRS,
    HARD_PARAPHRASE_PAIRS,
)
from bench.threshold_sweep import (
    DEFAULT_CANDIDATES_CSV,
    THRESHOLDS,
    evaluate_labeled_csv,
    evaluate_thresholds,
    evaluate_thresholds_with_guard,
    export_candidates_csv,
    fetch_mock_responses,
    select_candidate_pairs,
    wilson_ci_95,
)
from bench.workload_builder import (
    build_workload_and_pairs,
    near_miss_rule_based,
    paraphrase_rule_based,
)


def test_hard_seed_pairs_cover_at_least_50_hard_cases() -> None:
    total = len(HARD_PARAPHRASE_PAIRS) + len(HARD_NEAR_MISS_PAIRS)
    assert total >= 50
    categories = {p.category for p in HARD_NEAR_MISS_PAIRS}
    assert {"antonym", "negation", "number", "entity"}.issubset(categories)
    assert len(HARD_OUT_OF_SCOPE_TRICKY_PAIRS) == 10
    assert {
        "implicit_negation",
        "unit",
        "date",
        "pronoun",
        "swapped_subject",
    }.issubset({p.category for p in HARD_OUT_OF_SCOPE_TRICKY_PAIRS})


def test_workload_builder_mix_and_deterministic_rule_rewrites() -> None:
    sample_instructions = [
        f"Explain concept number {i} and how to increase speed safely."
        if i % 3 == 0
        else f"What is the best advantage of method {i} in computing?"
        for i in range(1200)
    ]
    workload, pairs = build_workload_and_pairs(
        sample_instructions,
        seed=42,
        unique_count=1000,
        repeat_count=500,
        paraphrase_count=500,
    )
    assert len(workload) == 2000
    assert sum(1 for row in workload if row["kind"] == "unique") == 1000
    assert sum(1 for row in workload if row["kind"] == "exact_repeat") == 500
    assert sum(1 for row in workload if row["kind"] == "paraphrase") == 500

    n_para = sum(1 for p in pairs if p["label"] == "paraphrase")
    n_nm = sum(1 for p in pairs if p["label"] == "near_miss")
    assert n_para == 275 + len(HARD_PARAPHRASE_PAIRS)
    assert n_nm >= len(HARD_NEAR_MISS_PAIRS) + 50

    import random

    rng = random.Random(1)
    p_rw = paraphrase_rule_based("What is the difference between TCP and UDP?", rng)
    assert p_rw != "What is the difference between TCP and UDP?"
    nm = near_miss_rule_based("Configure timeout for 5 seconds", rng)
    assert nm is not None and nm != "Configure timeout for 5 seconds"


def test_wilson_ci_and_threshold_sweep_table() -> None:
    lo, hi = wilson_ci_95(9, 10)
    assert 0.5 < lo < 0.9 < hi <= 1.0
    assert wilson_ci_95(0, 0) == (0.0, 0.0)

    scored = [
        {"prompt_a": "a1", "prompt_b": "b1", "label": "paraphrase", "similarity": 0.95},
        {"prompt_a": "a2", "prompt_b": "b2", "label": "paraphrase", "similarity": 0.85},
        {"prompt_a": "n1", "prompt_b": "m1", "label": "near_miss", "similarity": 0.91},
        {"prompt_a": "n2", "prompt_b": "m2", "label": "near_miss", "similarity": 0.75},
    ]
    rows = evaluate_thresholds(scored, thresholds=THRESHOLDS)
    assert len(rows) == 10
    assert rows[0].threshold == 0.80
    assert rows[-1].threshold == 0.98

    by_t = {r.threshold: r for r in rows}
    assert by_t[0.84].paraphrase_hits == 2
    assert by_t[0.84].near_miss_wrong_hits == 1
    assert by_t[0.92].paraphrase_hits == 1
    assert by_t[0.92].near_miss_wrong_hits == 0


async def test_candidate_csv_export_and_human_label_precision_evaluation(tmp_path: Path) -> None:
    scored = []
    for i in range(150):
        scored.append(
            {
                "prompt_a": f"paraphrase cached prompt {i}",
                "prompt_b": f"paraphrase query prompt {i}",
                "label": "paraphrase",
                "similarity": 0.84 + (i % 15) * 0.01,
            }
        )
    for i in range(80):
        scored.append(
            {
                "prompt_a": f"near miss cached prompt {i}",
                "prompt_b": f"near miss query prompt {i}",
                "label": "near_miss",
                "similarity": 0.81 + (i % 12) * 0.01,
            }
        )

    candidates = select_candidate_pairs(scored, [], min_candidates=200, min_similarity=0.80)
    assert len(candidates) >= 200

    mock_outputs = await fetch_mock_responses(candidates[:5])
    assert len(mock_outputs) == 5 and all(cached and fresh for cached, fresh in mock_outputs)

    csv_path = tmp_path / "candidates.csv"
    export_candidates_csv(csv_path, candidates[:5], mock_outputs)

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        loaded = list(csv.DictReader(handle))
    assert len(loaded) == 5
    assert set(loaded[0].keys()) == {
        "pair_id",
        "prompt_cached",
        "prompt_query",
        "similarity_score",
        "cached_response",
        "fresh_response",
        "guard_rejections",
        "human_label",
    }
    assert all(row["human_label"] == "" for row in loaded)

    # Unlabeled CSV raises ValueError
    with pytest.raises(ValueError, match="No human labels found"):
        evaluate_labeled_csv(csv_path)

    # Populate synthetic human labels and sweep JSON, then evaluate precision & decisions rule
    sweep_json = tmp_path / "sweep.json"
    sweep_rows = evaluate_thresholds(scored)
    sweep_json.write_text(
        json.dumps(
            {
                "thresholds": [
                    {
                        "threshold": r.threshold,
                        "paraphrase_hit_rate": r.paraphrase_hit_rate,
                        "near_miss_wrong_hit_rate": r.near_miss_wrong_hit_rate,
                    }
                    for r in sweep_rows
                ]
            }
        ),
        encoding="utf-8",
    )

    labelled_csv = tmp_path / "labelled.csv"
    with labelled_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(loaded[0].keys()))
        writer.writeheader()
        writer.writerow(
            {
                **loaded[0],
                "similarity_score": "0.950000",
                "guard_rejections": "",
                "human_label": "correct",
            }
        )
        writer.writerow(
            {
                **loaded[1],
                "similarity_score": "0.930000",
                "guard_rejections": "",
                "human_label": "correct",
            }
        )
        writer.writerow(
            {
                **loaded[2],
                "similarity_score": "0.890000",
                "guard_rejections": "antonym_mismatch",
                "human_label": "incorrect",
            }
        )

    eval_out = evaluate_labeled_csv(labelled_csv, sweep_json_path=sweep_json)
    assert eval_out["labeled_rows"] == 3
    by_t = {r["threshold"]: r for r in eval_out["thresholds"]}
    assert by_t[0.92]["matched"] == 2
    assert by_t[0.92]["precision"] == 1.0
    assert by_t[0.92]["with_guard_matched"] == 2
    assert by_t[0.92]["with_guard_precision"] == 1.0
    assert by_t[0.88]["matched"] == 3
    assert by_t[0.88]["precision"] == pytest.approx(0.6667, abs=1e-3)
    assert by_t[0.88]["with_guard_matched"] == 2
    assert by_t[0.88]["with_guard_precision"] == 1.0
    assert by_t[0.88]["guard_rejected_matched"] == 1
    assert by_t[0.88]["guard_rejected_incorrect"] == 1


def test_threshold_sweep_with_guard_comparison_and_scratch_default() -> None:
    assert Path("bench/scratch/semantic_candidates_to_label.csv") == DEFAULT_CANDIDATES_CSV

    scored = [
        {
            "prompt_a": "How do I open an account?",
            "prompt_b": "Can you tell me how to open an account?",
            "label": "paraphrase",
            "similarity": 0.94,
        },
        {
            "prompt_a": "How do I open an account?",
            "prompt_b": "How do I close an account?",
            "label": "near_miss",
            "similarity": 0.93,
        },
    ]
    out = evaluate_thresholds_with_guard(scored, thresholds=(0.90, 0.92), latency_iterations=2)
    assert out["guard_benchmarked_matches"] == 2
    assert out["guard_latency_us_per_match"] >= 0.0

    by_t = {r["threshold"]: r for r in out["thresholds"]}
    r92 = by_t[0.92]
    assert r92["paraphrase_hits"] == 1
    assert r92["with_guard_paraphrase_hits"] == 1
    assert r92["near_miss_wrong_hits"] == 1
    assert r92["with_guard_near_miss_wrong_hits"] == 0
    assert r92["guard_rejected_near_misses"] == 1
    assert r92["guard_rejection_reasons"] == {"antonym_mismatch": 1}

