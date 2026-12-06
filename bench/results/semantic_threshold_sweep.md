# Semantic Cache Threshold Sweep (S16)

- **Generated (UTC):** 2026-12-06T17:15:35.884399+00:00
- **Dataset:** `databricks/databricks-dolly-15k` (`CC-BY-SA-3.0`) + curated hard pairs
- **Workload summary:** {'total': 2000, 'unique': 1000, 'paraphrase': 500, 'exact_repeat': 500}
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (L2-normalized cosine similarity)
- **Machine:** AMD Ryzen 5 5600H with Radeon Graphics | 12 logical CPUs | 15.34 GB RAM | Windows-11-10.0.26200-SP0
- **Libraries:** `sentence-transformers=4.1.0`, `torch=2.15.0+cpu`, `transformers=4.57.6`, `numpy=2.5.5`

- **Semantic Guard latency per match:** `111.97 µs` (averaged over `431` matches `>= 0.80`)

## Sweep Results (`0.80` to `0.98`, step `0.02`, Without vs With Semantic Guard)

| Threshold | No-Guard Paraphrase Hits (95% CI) | With-Guard Paraphrase Hits (95% CI) | No-Guard Near-Miss Wrong Hits (95% CI) | With-Guard Near-Miss Wrong Hits (95% CI) |
|---:|---:|---:|---:|---:|
| 0.80 | 283/300 (94.3% [91.1%, 96.4%]) | 283/300 (94.3% [91.1%, 96.4%]) | 148/170 (87.1% [81.2%, 91.3%]) | 14/170 (8.2% [5.0%, 13.4%]) |
| 0.82 | 282/300 (94.0% [90.7%, 96.2%]) | 282/300 (94.0% [90.7%, 96.2%]) | 146/170 (85.9% [79.8%, 90.3%]) | 14/170 (8.2% [5.0%, 13.4%]) |
| 0.84 | 279/300 (93.0% [89.5%, 95.4%]) | 279/300 (93.0% [89.5%, 95.4%]) | 144/170 (84.7% [78.5%, 89.3%]) | 14/170 (8.2% [5.0%, 13.4%]) |
| 0.86 | 279/300 (93.0% [89.5%, 95.4%]) | 279/300 (93.0% [89.5%, 95.4%]) | 139/170 (81.8% [75.3%, 86.9%]) | 14/170 (8.2% [5.0%, 13.4%]) |
| 0.88 | 277/300 (92.3% [88.8%, 94.8%]) | 277/300 (92.3% [88.8%, 94.8%]) | 132/170 (77.6% [70.8%, 83.3%]) | 14/170 (8.2% [5.0%, 13.4%]) |
| 0.90 | 274/300 (91.3% [87.6%, 94.0%]) | 274/300 (91.3% [87.6%, 94.0%]) | 128/170 (75.3% [68.3%, 81.2%]) | 14/170 (8.2% [5.0%, 13.4%]) |
| 0.92 | 271/300 (90.3% [86.5%, 93.2%]) | 271/300 (90.3% [86.5%, 93.2%]) | 120/170 (70.6% [63.3%, 76.9%]) | 13/170 (7.6% [4.5%, 12.6%]) |
| 0.94 | 246/300 (82.0% [77.3%, 85.9%]) | 246/300 (82.0% [77.3%, 85.9%]) | 107/170 (62.9% [55.5%, 69.8%]) | 11/170 (6.5% [3.6%, 11.2%]) |
| 0.96 | 198/300 (66.0% [60.5%, 71.1%]) | 198/300 (66.0% [60.5%, 71.1%]) | 85/170 (50.0% [42.6%, 57.4%]) | 10/170 (5.9% [3.2%, 10.5%]) |
| 0.98 | 72/300 (24.0% [19.5%, 29.1%]) | 72/300 (24.0% [19.5%, 29.1%]) | 42/170 (24.7% [18.8%, 31.7%]) | 8/170 (4.7% [2.4%, 9.0%]) |

## Out-of-Scope Tricky Pairs Check (10 Unmodeled Cases)

- **Passed `SemanticGuard` wrongly (feature check alone):** `9/10` (`>= 0.80` similarity & passed guard: `8`, `>= 0.92`: `8`)
- These 10 cases test categories the guard was **not** designed for (implicit negation like `rarely`/`hardly`/`instead of`, lowercase units `10 mg` vs `10 g`, ambiguous dates, pronoun antecedents, and swapped subjects); all are retained in `near_miss` totals above.

## Limitations of this measurement

- **Post-hoc guard design:** `SemanticGuard` was designed after inspecting the near-miss failure categories (`antonym`, `negation`, `number`, `entity`), so guard reductions on those categories are post-hoc rather than blinded held-out validation.
- **Partly synthetic benchmark data:** Both the paraphrase and near-miss sets combine partly synthetic, template/rule-based rewrites (`bench/workload_builder.py`) with hand-written seed pairs (`bench/hard_seed_pairs.py`) rather than real production traffic.
- **Statistical `<= 3%` rule is not met:** Across all tested thresholds (`0.80` to `0.98`), the 95% confidence intervals on the near-miss wrong-hit rate have upper bounds above `3.0%` even with the guard enabled.
- **Not a production wrong-hit rate; opt-in is the control:** These figures do not establish a production wrong-hit rate. The actual safety control in production is `SEMANTIC_CACHE_DEFAULT_ENABLED=false` (per-key opt-in via `semantic_cache_enabled`).

## Manual Labeling Status

- Candidate pairs exported for manual review (`250` rows, includes `guard_rejections` column): `bench\scratch\semantic_candidates_to_label.csv`
- `SEMANTIC_THRESHOLD` has **not** been modified yet (kept at `0.92`) pending hand-labeling of the CSV.
