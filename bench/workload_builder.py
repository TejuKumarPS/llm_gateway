"""Reproducible Dolly 2,000-prompt workload and labelled evaluation-pair builder (S16).

Generates without paid APIs:
  1. A ~2,000-prompt workload JSONL (`unique=1000`, `exact_repeat=500`, `paraphrase=500`)
     in `bench/scratch/dolly_workload_2000.jsonl` (gitignored).
  2. Labelled `(prompt_a, prompt_b, label, source)` pairs combining rule-based
     Dolly paraphrases/near-misses and `bench/hard_seed_pairs.py` (>= 50 hard cases).
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from bench.hard_seed_pairs import HARD_NEAR_MISS_PAIRS, HARD_PARAPHRASE_PAIRS

DEFAULT_DOLLY_PATH = Path("bench/scratch/databricks-dolly-15k.jsonl")
DEFAULT_WORKLOAD_PATH = Path("bench/scratch/dolly_workload_2000.jsonl")
DEFAULT_PAIRS_PATH = Path("bench/scratch/labelled_pairs.jsonl")

_SYNONYM_SWAPS: tuple[tuple[str, str], ...] = (
    ("explain", "describe"),
    ("describe", "explain"),
    ("create", "build"),
    ("build", "create"),
    ("advantages", "benefits"),
    ("benefits", "advantages"),
    ("differences", "distinctions"),
    ("difference", "distinction"),
    ("important", "essential"),
    ("common", "typical"),
    ("methods", "ways"),
    ("examples", "illustrations"),
    ("simple", "basic"),
    ("summarize", "briefly explain"),
    ("provide", "give"),
    ("compute", "calculate"),
    ("calculate", "compute"),
    ("steps", "instructions"),
)

_TEMPLATES: tuple[str, ...] = (
    "Could you answer: {prompt}",
    "Please help me understand: {prompt}",
    "Can you clarify this question: {prompt}",
    "I want to know: {prompt}",
    "Briefly answer this: {prompt}",
)

_ANTONYM_SWAPS: tuple[tuple[str, str], ...] = (
    ("increase", "decrease"),
    ("decrease", "increase"),
    ("advantages", "disadvantages"),
    ("best", "worst"),
    ("start", "stop"),
    ("open", "close"),
    ("enable", "disable"),
    ("before", "after"),
    ("minimum", "maximum"),
    ("largest", "smallest"),
    ("most", "least"),
    ("faster", "slower"),
    ("pros", "cons"),
)

_NUMBER_RE = re.compile(r"\b(\d+)\b")


def load_dolly_instructions(
    dolly_path: Path,
    *,
    min_words: int = 5,
    max_chars: int = 240,
) -> list[str]:
    """Read clean standalone instructions (no external context) from Dolly JSONL."""
    prompts: list[str] = []
    seen: set[str] = set()
    with dolly_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row: dict[str, Any] = json.loads(line)
            if str(row.get("context") or "").strip():
                continue
            text = re.sub(r"\s+", " ", str(row.get("instruction") or "").strip())
            if len(text) > max_chars or len(text.split()) < min_words:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            prompts.append(text)
    return prompts


def paraphrase_rule_based(prompt: str, rng: random.Random) -> str:
    """Create a rule/template-based paraphrase without paid APIs."""
    text = prompt.strip()
    words = text.split()

    # Apply up to one word-level synonym replacement if available
    lower_words = [w.strip(".,?!:;").lower() for w in words]
    replaced = False
    for src, dst in rng.sample(list(_SYNONYM_SWAPS), k=len(_SYNONYM_SWAPS)):
        for i, lw in enumerate(lower_words):
            if lw == src:
                orig = words[i]
                punct = orig[len(lw) :] if orig.lower().startswith(lw) else ""
                replacement = dst.capitalize() if i == 0 and orig[0].isupper() else dst
                words[i] = replacement + punct
                replaced = True
                break
        if replaced:
            break

    candidate = " ".join(words)

    # Apply surface reformulation depending on prefix or template
    lower = candidate.lower()
    if lower.startswith("what is ") or lower.startswith("what are "):
        candidate = rng.choice(
            [
                f"Can you tell me {candidate[0].lower()}{candidate[1:]}",
                f"Explain {candidate[0].lower()}{candidate[1:]}".rstrip("?"),
            ]
        )
    elif lower.startswith("how do i ") or lower.startswith("how can i "):
        rest = candidate.split(" ", 3)[3]
        candidate = rng.choice(
            [
                f"What is the way to {rest}",
                f"Steps to {rest}".rstrip("?"),
            ]
        )
    elif not replaced or rng.random() < 0.45:
        tpl = rng.choice(_TEMPLATES)
        lower_lead = candidate[0].lower() + candidate[1:]
        lower_body = lower_lead.rstrip("?.!") + "?"
        candidate = tpl.format(prompt=candidate, lower_lead=lower_lead, lower_body=lower_body)

    candidate = re.sub(r"\s+", " ", candidate).strip()
    if candidate == prompt.strip():
        candidate = f"Please explain: {prompt.strip()}"
    return candidate


def near_miss_rule_based(prompt: str, rng: random.Random) -> str | None:
    """Create a lexically similar negative by flipping numbers, antonyms, or negation."""
    # 1. Try antonym swap
    for src, dst in _ANTONYM_SWAPS:
        pattern = re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE)
        if pattern.search(prompt):
            mutated = pattern.sub(dst, prompt, count=1)
            if mutated != prompt:
                return mutated

    # 2. Try number perturbation
    match = _NUMBER_RE.search(prompt)
    if match:
        num = int(match.group(1))
        alt = num * 10 if num < 100 else max(1, num // 2)
        if alt == num:
            alt = num + 5
        return prompt[: match.start()] + str(alt) + prompt[match.end() :]

    # 3. Try grammatical copula / modal negation injection
    for pos, neg in (
        (" should I ", " should I not "),
        (" can I ", " can I not "),
        (" do I ", " do I not "),
        (" does it ", " does it not "),
        (" is ", " is not "),
        (" are ", " are not "),
        (" can ", " cannot "),
        (" do ", " do not "),
        (" does ", " does not "),
        (" should ", " should not "),
    ):
        if pos in prompt:
            return prompt.replace(pos, neg, 1)

    del rng
    return None


def build_workload_and_pairs(
    instructions: list[str],
    *,
    seed: int = 42,
    unique_count: int = 1000,
    repeat_count: int = 500,
    paraphrase_count: int = 500,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Build deterministic ~2,000-prompt workload and labelled evaluation pairs."""
    if len(instructions) < unique_count:
        raise ValueError(
            f"Need at least {unique_count} instructions, got {len(instructions)}"
        )

    rng = random.Random(seed)
    pool = list(instructions)
    rng.shuffle(pool)

    unique_prompts = pool[:unique_count]
    remainder_pool = pool[unique_count:]

    exact_sources = rng.choices(unique_prompts, k=repeat_count)

    workload: list[dict[str, Any]] = []
    for p in unique_prompts:
        workload.append({"prompt": p, "kind": "unique", "source": "dolly"})
    for p in exact_sources:
        workload.append({"prompt": p, "kind": "exact_repeat", "source": "dolly"})

    # Include curated hard paraphrase prompts inside the 500 paraphrases alongside Dolly rewrites
    hard_p_count = min(len(HARD_PARAPHRASE_PAIRS), paraphrase_count)
    dolly_p_count = paraphrase_count - hard_p_count
    dolly_p_bases = rng.choices(unique_prompts, k=dolly_p_count)

    labelled_pairs: list[dict[str, str]] = []
    for base in dolly_p_bases:
        para = paraphrase_rule_based(base, rng)
        workload.append({"prompt": para, "kind": "paraphrase", "source": "dolly_rule"})
        labelled_pairs.append(
            {
                "prompt_a": base,
                "prompt_b": para,
                "label": "paraphrase",
                "category": "dolly_rule",
            }
        )

    for seed_pair in HARD_PARAPHRASE_PAIRS[:hard_p_count]:
        workload.append(
            {"prompt": seed_pair.prompt_b, "kind": "paraphrase", "source": "hard_seed"}
        )

    # Build ~275 Dolly paraphrases + 25 hard paraphrases, and >=160 near-misses
    if len(labelled_pairs) > 275:
        labelled_pairs = labelled_pairs[:275]
    for seed_pair in HARD_PARAPHRASE_PAIRS:
        labelled_pairs.append(
            {
                "prompt_a": seed_pair.prompt_a,
                "prompt_b": seed_pair.prompt_b,
                "label": "paraphrase",
                "category": seed_pair.category,
            }
        )

    near_misses: list[dict[str, str]] = [
        {
            "prompt_a": sp.prompt_a,
            "prompt_b": sp.prompt_b,
            "label": "near_miss",
            "category": sp.category,
        }
        for sp in HARD_NEAR_MISS_PAIRS
    ]

    rule_nm_added = 0
    for instr in remainder_pool:
        mutated = near_miss_rule_based(instr, rng)
        if mutated is not None:
            near_misses.append(
                {
                    "prompt_a": instr,
                    "prompt_b": mutated,
                    "label": "near_miss",
                    "category": "dolly_rule_nearmiss",
                }
            )
            rule_nm_added += 1
            if rule_nm_added >= 105:
                break

    labelled_pairs.extend(near_misses)
    rng.shuffle(workload)
    return workload, labelled_pairs


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 2,000-prompt Dolly workload & pairs.")
    parser.add_argument("--dolly-path", type=Path, default=DEFAULT_DOLLY_PATH)
    parser.add_argument("--workload-out", type=Path, default=DEFAULT_WORKLOAD_PATH)
    parser.add_argument("--pairs-out", type=Path, default=DEFAULT_PAIRS_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    instructions = load_dolly_instructions(args.dolly_path)
    workload, pairs = build_workload_and_pairs(instructions, seed=args.seed)
    write_jsonl(args.workload_out, workload)
    write_jsonl(args.pairs_out, pairs)

    n_para = sum(1 for p in pairs if p["label"] == "paraphrase")
    n_nm = sum(1 for p in pairs if p["label"] == "near_miss")
    print(
        f"Built workload={len(workload)} prompts -> {args.workload_out}; "
        f"labelled pairs={len(pairs)} (paraphrase={n_para}, near_miss={n_nm}) -> {args.pairs_out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
