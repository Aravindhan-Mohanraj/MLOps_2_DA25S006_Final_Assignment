"""
Stage 2 — Preprocessing: clean text, encode labels, train/val/test split.

Reads from data/raw/, writes to data/processed/.
All splits saved as parquet for reproducibility.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def encode_labels(df: pd.DataFrame, label_map: dict) -> pd.DataFrame:
    df = df.copy()
    df["label_id"] = df["label"].map(label_map)
    missing = df["label_id"].isna().sum()
    if missing > 0:
        print(f"[preprocess] WARNING: {missing} rows with unmapped labels — dropping.")
        df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)
    return df


def preprocess(raw_dir: str, processed_dir: str, params: dict) -> None:
    raw_path = Path(raw_dir)
    out_path = Path(processed_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    label_map: dict = params["models"]["label_map"]
    test_size: float = params["data"]["test_size"]
    val_size: float = params["data"]["val_size"]
    seed: int = params["data"]["random_seed"]
    max_resume: int = params["data"]["max_resume_length"]
    max_jd: int = params["data"]["max_jd_length"]

    # Load all parquet splits and merge
    dfs = []
    for pq in sorted(raw_path.glob("*.parquet")):
        dfs.append(pd.read_parquet(pq))
    df = pd.concat(dfs, ignore_index=True)
    print(f"[preprocess] Loaded {len(df)} total rows from {raw_dir}")

    # Clean
    df["resume_text"] = df["resume_text"].apply(clean_text)
    df["job_description_text"] = df["job_description_text"].apply(clean_text)

    # Truncate at character level (tokeniser handles tokens later)
    df["resume_text"] = df["resume_text"].str[:max_resume * 6]  # ~6 chars per token avg
    df["job_description_text"] = df["job_description_text"].str[:max_jd * 6]

    # Encode labels
    df = encode_labels(df, label_map)

    # Drop empty texts
    df = df[(df["resume_text"].str.len() > 10) & (df["job_description_text"].str.len() > 10)]
    print(f"[preprocess] After cleaning: {len(df)} rows")

    # Split: train / val / test
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["label_id"])
    val_ratio = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_df, test_size=val_ratio, random_state=seed, stratify=train_df["label_id"]
    )

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        dest = out_path / f"{split_name}.parquet"
        split_df.reset_index(drop=True).to_parquet(str(dest))
        dist = split_df["label"].value_counts().to_dict()
        print(f"[preprocess] {split_name}: {len(split_df)} rows | distribution: {dist}")

    print(f"[preprocess] Done. Splits saved to {processed_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    with open(args.params) as f:
        params = yaml.safe_load(f)

    preprocess(
        raw_dir=params["data"]["raw_dir"],
        processed_dir=params["data"]["processed_dir"],
        params=params,
    )


if __name__ == "__main__":
    main()
