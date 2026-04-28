"""
Stage 3 — Feature baseline statistics.

Computes text-length statistics (mean, variance, distribution) per split
and logs them to MLflow as a baseline for future drift detection.

These baselines are compared at inference time via Prometheus/Grafana.
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml

from src.utils.mlflow_tracker import log_feature_stats, setup_experiment


def compute_text_stats(series: pd.Series, name: str) -> dict:
    lengths = series.str.len().dropna()
    return {
        f"{name}_mean_chars": float(lengths.mean()),
        f"{name}_std_chars": float(lengths.std()),
        f"{name}_min_chars": float(lengths.min()),
        f"{name}_max_chars": float(lengths.max()),
        f"{name}_median_chars": float(lengths.median()),
        f"{name}_p25_chars": float(np.percentile(lengths, 25)),
        f"{name}_p75_chars": float(np.percentile(lengths, 75)),
    }


def compute_label_distribution(series: pd.Series) -> dict:
    counts = series.value_counts(normalize=True).to_dict()
    return {f"label_pct_{k.replace(' ', '_')}": round(v, 4) for k, v in counts.items()}


def compute_feature_baselines(processed_dir: str, params: dict) -> dict:
    train_df = pd.read_parquet(Path(processed_dir) / "train.parquet")

    stats = {}
    stats.update(compute_text_stats(train_df["resume_text"], "resume"))
    stats.update(compute_text_stats(train_df["job_description_text"], "jd"))
    stats.update(compute_label_distribution(train_df["label"]))
    stats["train_rows"] = len(train_df)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    with open(args.params) as f:
        params = yaml.safe_load(f)

    processed_dir = params["data"]["processed_dir"]
    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_phase1"]

    setup_experiment(tracking_uri, experiment_name)

    with mlflow.start_run(run_name="feature_baseline_stats", nested=False):
        stats = compute_feature_baselines(processed_dir, params)

        # Log all stats as MLflow metrics so they appear on the tracking UI
        mlflow.log_metrics(stats)

        # Also log as a JSON artifact for drift comparison
        log_feature_stats(stats, artifact_dir="artifacts")

        # Write to DVC-tracked output directory
        data_stats_dir = Path("artifacts/data_stats")
        data_stats_dir.mkdir(parents=True, exist_ok=True)
        (data_stats_dir / "feature_baseline_stats.json").write_text(
            json.dumps(stats, indent=2)
        )

        print("[feature_engineering] Feature baseline stats logged to MLflow:")
        for k, v in stats.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
