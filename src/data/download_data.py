"""
Stage 1 — Download dataset from HuggingFace Hub.

Saves train/test splits as parquet under data/raw/.
Run via: python src/data/download_data.py  OR  dvc repro
"""

import argparse
import json
import sys
from pathlib import Path

import yaml


def load_params(params_path: str = "params.yaml") -> dict:
    with open(params_path) as f:
        return yaml.safe_load(f)


def download(dataset_name: str, raw_dir: str) -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package not installed. Run: pip install datasets")
        sys.exit(1)

    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    print(f"[download] Fetching '{dataset_name}' from HuggingFace Hub...")
    ds = load_dataset(dataset_name)

    for split_name, split_data in ds.items():
        out_path = raw_path / f"{split_name}.parquet"
        split_data.to_parquet(str(out_path))
        print(f"[download] Saved {split_name}: {len(split_data)} rows → {out_path}")

    meta = {
        "dataset_name": dataset_name,
        "splits": {k: len(v) for k, v in ds.items()},
        "columns": list(ds[list(ds.keys())[0]].features.keys()),
    }
    (raw_path / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[download] Metadata saved → {raw_path / 'meta.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    download(
        dataset_name=params["data"]["dataset_name"],
        raw_dir=params["data"]["raw_dir"],
    )


if __name__ == "__main__":
    main()
