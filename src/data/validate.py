"""
Stage 1b — Data validation: schema checks and null-value detection.

Raises ValueError if required columns are missing or null-rate exceeds threshold.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REQUIRED_COLUMNS = {"resume_text", "job_description_text", "label"}
VALID_LABELS = {"Good Fit", "Potential Fit", "Not Fit"}
MAX_NULL_RATE = 0.02  # 2% tolerance


def validate_split(df: pd.DataFrame, split_name: str) -> dict:
    report = {"split": split_name, "rows": len(df), "issues": []}

    # Schema check
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        report["issues"].append(f"Missing columns: {missing_cols}")

    # Null check
    for col in REQUIRED_COLUMNS & set(df.columns):
        null_rate = df[col].isna().mean()
        if null_rate > MAX_NULL_RATE:
            report["issues"].append(f"'{col}' null_rate={null_rate:.3f} exceeds threshold {MAX_NULL_RATE}")

    # Label check
    if "label" in df.columns:
        unknown = set(df["label"].unique()) - VALID_LABELS
        if unknown:
            report["issues"].append(f"Unknown labels: {unknown}")

    report["valid"] = len(report["issues"]) == 0
    return report


def validate_all(raw_dir: str) -> None:
    raw_path = Path(raw_dir)
    all_reports = []

    for parquet_file in sorted(raw_path.glob("*.parquet")):
        df = pd.read_parquet(parquet_file)
        report = validate_split(df, parquet_file.stem)
        all_reports.append(report)
        status = "OK" if report["valid"] else "FAILED"
        print(f"[validate] {parquet_file.stem}: {status} — {len(df)} rows | issues: {report['issues']}")

    failed = [r for r in all_reports if not r["valid"]]
    if failed:
        print(f"\n[validate] VALIDATION FAILED for {len(failed)} split(s). Aborting pipeline.")
        sys.exit(1)

    print("[validate] All splits passed validation.")
    (raw_path / "validation_report.json").write_text(json.dumps(all_reports, indent=2))


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    with open(args.params) as f:
        params = yaml.safe_load(f)
    validate_all(params["data"]["raw_dir"])


if __name__ == "__main__":
    main()
