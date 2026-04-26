"""
Integration tests — verify that pipeline stages produce expected outputs.

These tests run against real files (data/processed/) so they require
the DVC pipeline to have been run at least once (dvc repro).
Skip gracefully if data is not yet available.
"""

import pytest
from pathlib import Path
import pandas as pd


PROCESSED_DIR = Path("data/processed")
REQUIRED_COLUMNS = {"resume_text", "job_description_text", "label", "label_id"}
VALID_LABELS = {0, 1, 2}


@pytest.mark.skipif(
    not (PROCESSED_DIR / "train.parquet").exists(),
    reason="data/processed/train.parquet not found — run dvc repro first",
)
def test_train_split_schema():
    df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    assert REQUIRED_COLUMNS.issubset(set(df.columns))
    assert len(df) > 0


@pytest.mark.skipif(
    not (PROCESSED_DIR / "train.parquet").exists(),
    reason="data/processed not available",
)
def test_all_label_ids_valid():
    for split in ["train", "val", "test"]:
        path = PROCESSED_DIR / f"{split}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        assert set(df["label_id"].unique()).issubset(VALID_LABELS), \
            f"Unexpected label_id values in {split}"


@pytest.mark.skipif(
    not (PROCESSED_DIR / "train.parquet").exists(),
    reason="data/processed not available",
)
def test_no_empty_texts():
    for split in ["train", "val", "test"]:
        path = PROCESSED_DIR / f"{split}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        assert df["resume_text"].str.len().min() > 0
        assert df["job_description_text"].str.len().min() > 0


@pytest.mark.skipif(
    not Path("models/production_model.txt").exists(),
    reason="Phase 2 not completed — production_model.txt not found",
)
def test_production_model_info_complete():
    info = {}
    for line in Path("models/production_model.txt").read_text().strip().splitlines():
        k, v = line.split("=", 1)
        info[k.strip()] = v.strip()
    assert "run_id" in info
    assert "model_id" in info
    assert "test_macro_f1" in info
