"""Download `databricks/databricks-dolly-15k` into gitignored `bench/scratch/`.

Dataset license: Creative Commons Attribution-ShareAlike 3.0 Unported (CC-BY-SA-3.0).
Attribution: Databricks, Inc. (https://huggingface.co/datasets/databricks/databricks-dolly-15k).
This repository commits only the download/builder scripts, NOT the raw dataset file.
"""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "databricks/databricks-dolly-15k"
FILENAME = "databricks-dolly-15k.jsonl"
DATASET_LICENSE = "CC-BY-SA-3.0"
DEFAULT_OUTPUT = Path("bench/scratch/databricks-dolly-15k.jsonl")


def download_dolly(output_path: Path = DEFAULT_OUTPUT, *, force: bool = False) -> Path:
    """Fetch `databricks-dolly-15k.jsonl` via Hugging Face Hub into `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        return output_path

    downloaded = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        local_dir=str(output_path.parent),
    )
    resolved = Path(downloaded)
    if resolved.resolve() != output_path.resolve():
        output_path.write_bytes(resolved.read_bytes())
    return output_path


def summarize_dataset(path: Path) -> dict[str, object]:
    """Count rows and compute SHA-256 digest of the downloaded JSONL file."""
    data = path.read_bytes()
    rows = sum(1 for line in data.splitlines() if line.strip())
    digest = hashlib.sha256(data).hexdigest()
    return {
        "repo_id": REPO_ID,
        "license": DATASET_LICENSE,
        "path": str(path),
        "rows": rows,
        "sha256": digest,
        "bytes": len(data),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Databricks Dolly 15k dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out = download_dolly(args.output, force=args.force)
    summary = summarize_dataset(out)
    print(
        f"Downloaded {summary['repo_id']} ({summary['license']}) -> "
        f"{summary['path']} ({summary['rows']} rows, sha256={summary['sha256'][:12]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
