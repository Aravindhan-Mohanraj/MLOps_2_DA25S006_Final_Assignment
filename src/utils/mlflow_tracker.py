"""
MLflow experiment tracking utilities.

Handles: experiment setup, param/metric/artifact logging,
confusion matrix artifacts, and model registration to MLflow Model Registry.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import seaborn as sns
from mlflow.tracking import MlflowClient


def setup_experiment(tracking_uri: str, experiment_name: str) -> str:
    """Point MLflow at the tracking server and create/fetch the experiment."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    return exp.experiment_id


def log_params(params: dict) -> None:
    """Flatten nested params dict and log every leaf to the active run."""
    mlflow.log_params(_flatten(params))


def log_epoch_metrics(metrics: dict, step: int) -> None:
    """Log a dict of scalar metrics at a given epoch step."""
    for key, val in metrics.items():
        mlflow.log_metric(key, val, step=step)


def log_confusion_matrix(cm, class_names: list[str], artifact_dir: str = "artifacts") -> None:
    """Save confusion matrix heatmap and log it as an MLflow artifact."""
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    path = out / "confusion_matrix.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path), artifact_path="plots")


def log_classification_report(report: dict, artifact_dir: str = "artifacts") -> None:
    """Save sklearn classification report JSON and log as artifact."""
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "classification_report.json"
    path.write_text(json.dumps(report, indent=2))
    mlflow.log_artifact(str(path), artifact_path="metrics")


def log_feature_stats(stats: dict, artifact_dir: str = "artifacts") -> None:
    """Log feature baseline statistics (mean, variance, distribution) as artifact."""
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "feature_baseline_stats.json"
    path.write_text(json.dumps(stats, indent=2))
    mlflow.log_artifact(str(path), artifact_path="data_stats")


def log_model_checkpoint(model, artifact_path: str = "model") -> None:
    """Log a PyTorch model to the active MLflow run."""
    mlflow.pytorch.log_model(model, artifact_path=artifact_path)


def register_best_model(run_id: str, model_name: str, stage: str = "Production") -> None:
    """Register a run's model in MLflow Model Registry and promote to stage."""
    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri, model_name)
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage=stage,
        archive_existing_versions=True,
    )
    print(f"[MLflow] Registered '{model_name}' v{mv.version} → {stage} (run_id={run_id})")


def get_best_run(experiment_name: str, metric: str = "val_macro_f1") -> dict:
    """Return run_id and metrics of the best run in an experiment by metric (higher=better)."""
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found in MLflow")
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"No completed runs in '{experiment_name}'")
    best = runs[0]
    print(f"[MLflow] Best run: {best.info.run_id} | {metric}={best.data.metrics.get(metric):.4f}")
    return {"run_id": best.info.run_id, "metrics": best.data.metrics, "params": best.data.params}


def _flatten(d: dict, parent_key: str = "", sep: str = ".") -> dict:
    items: list = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            items.append((new_key, str(v)))
        else:
            items.append((new_key, v))
    return dict(items)
