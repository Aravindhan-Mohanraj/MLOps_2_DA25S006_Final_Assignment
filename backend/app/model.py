"""
Model loader and inference engine.

Loads the Production model from MLflow Model Registry on startup.
Inference is stateless — one model instance shared across all requests.
"""

import os
import time
from pathlib import Path
from typing import Optional

import mlflow.pytorch
import torch
import yaml
from transformers import AutoTokenizer

from backend.app.metrics import MODEL_LOAD_ERRORS, MODEL_VERSION_GAUGE

LABEL_NAMES = ["Good Fit", "Potential Fit", "No Fit"]
_model = None
_tokenizer = None
_model_version: Optional[str] = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load_params() -> dict:
    with open("params.yaml") as f:
        return yaml.safe_load(f)


def load_model() -> None:
    global _model, _tokenizer, _model_version

    params = _load_params()
    model_uri = params["api"]["model_uri"]
    # Prefer env var (set by docker-compose) over params.yaml for tracking URI
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])

    mlflow.set_tracking_uri(tracking_uri)

    try:
        print(f"[model] Loading from MLflow: {model_uri}")
        _model = mlflow.pytorch.load_model(model_uri, map_location=_device)
        _model.eval()

        # Derive HF tokenizer from the registered model's params
        client = mlflow.tracking.MlflowClient()
        registered_name = params["mlflow"]["model_name"]
        versions = client.get_latest_versions(registered_name, stages=["Production"])
        if versions:
            _model_version = versions[0].version
            run_id = versions[0].run_id
            run = client.get_run(run_id)
            hf_name = run.data.params.get("hf_name", "sentence-transformers/all-MiniLM-L6-v2")
        else:
            hf_name = "sentence-transformers/all-MiniLM-L6-v2"
            _model_version = "unknown"

        _tokenizer = AutoTokenizer.from_pretrained(hf_name)
        MODEL_VERSION_GAUGE.labels(version=str(_model_version)).set(1)
        print(f"[model] Loaded model v{_model_version} on {_device} | tokenizer: {hf_name}")

    except Exception as exc:
        MODEL_LOAD_ERRORS.inc()
        print(f"[model] ERROR loading model: {exc}")
        raise


def is_loaded() -> bool:
    return _model is not None


def get_model_version() -> Optional[str]:
    return _model_version


def predict(resume_text: str, job_description: str) -> dict:
    """Run inference and return verdict, confidence, and per-class probabilities."""
    params = _load_params()
    max_r = params["data"]["max_resume_length"]
    max_j = params["data"]["max_jd_length"]

    resume_enc = _tokenizer(
        resume_text,
        max_length=max_r,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    jd_enc = _tokenizer(
        job_description,
        max_length=max_j,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    with torch.no_grad():
        logits = _model(
            resume_input_ids=resume_enc["input_ids"].to(_device),
            resume_attention_mask=resume_enc["attention_mask"].to(_device),
            jd_input_ids=jd_enc["input_ids"].to(_device),
            jd_attention_mask=jd_enc["attention_mask"].to(_device),
        )

    probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()
    pred_idx = int(torch.argmax(torch.tensor(probs)))

    return {
        "verdict": LABEL_NAMES[pred_idx],
        "confidence": round(probs[pred_idx], 4),
        "probabilities": {
            LABEL_NAMES[i]: round(p, 4) for i, p in enumerate(probs)
        },
    }
