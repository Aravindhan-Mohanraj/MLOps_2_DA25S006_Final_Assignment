"""
conftest.py — pytest session hooks that write test_summary.json after every run.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

# One-line description for each test function.
TEST_DESCRIPTIONS = {
    # ── Preprocessing ────────────────────────────────────────────────────────
    "test_clean_text_strips_whitespace": (
        "Verifies that leading/trailing whitespace is collapsed and removed from text input."
    ),
    "test_clean_text_removes_newlines": (
        "Verifies that newline and tab characters are stripped from text."
    ),
    "test_clean_text_non_string_returns_empty": (
        "Verifies that non-string inputs (None, int) return an empty string instead of crashing."
    ),
    "test_encode_labels_maps_correctly": (
        "Verifies that label strings are mapped to the correct integer IDs."
    ),
    "test_encode_labels_drops_unknown": (
        "Verifies that rows with labels not in the label map are dropped during encoding."
    ),
    # ── BiEncoder model ──────────────────────────────────────────────────────
    "test_model_output_shape": (
        "Verifies that the BiEncoder forward pass returns logits of shape [batch_size, 3]."
    ),
    "test_encoder_frozen_by_default": (
        "Verifies that encoder parameters have no gradients when freeze_encoder=True."
    ),
    "test_unfreeze_encoder": (
        "Verifies that encoder parameters become trainable after calling unfreeze_encoder()."
    ),
    "test_classifier_requires_grad": (
        "Verifies that the classifier head parameters always require gradients."
    ),
    # ── API endpoints ────────────────────────────────────────────────────────
    "test_health_returns_model_not_loaded": (
        "Verifies /health returns status=ok with model_loaded=False when no model is loaded."
    ),
    "test_ready_503_when_model_not_loaded": (
        "Verifies /ready returns HTTP 503 when the model has not finished loading."
    ),
    "test_predict_returns_verdict": (
        "Verifies /predict returns verdict, confidence, probabilities, and inference_latency_ms."
    ),
    "test_predict_rejects_empty_resume": (
        "Verifies /predict returns HTTP 422 (validation error) when resume_text is empty."
    ),
    "test_metrics_endpoint_accessible": (
        "Verifies /metrics returns HTTP 200 with Prometheus-format resume_fit metrics."
    ),
    # ── Integration / pipeline ───────────────────────────────────────────────
    "test_train_split_schema": (
        "Verifies the processed train.parquet contains all required columns after dvc repro."
    ),
    "test_all_label_ids_valid": (
        "Verifies all label_id values in train/val/test splits are within {0, 1, 2}."
    ),
    "test_no_empty_texts": (
        "Verifies no resume or job-description text is empty in any processed data split."
    ),
    "test_production_model_info_complete": (
        "Verifies production_model.txt contains run_id, model_id, and test_macro_f1 after phase 2."
    ),
}


def _category(nodeid: str) -> str:
    if "unit" in nodeid:
        return "unit"
    if "integration" in nodeid:
        return "integration"
    return "other"


_test_results: list = []
_session_start: float = 0.0


def pytest_configure(config):
    global _session_start
    _session_start = time.time()


def pytest_runtest_logreport(report):
    if report.when != "call" and not (
        report.when == "setup" and report.skipped
    ):
        return

    name = report.nodeid.split("::")[-1]
    result = {
        "id": report.nodeid,
        "name": name,
        "category": _category(report.nodeid),
        "description": TEST_DESCRIPTIONS.get(name, "No description available."),
        "status": (
            "passed" if report.passed
            else "skipped" if report.skipped
            else "failed"
        ),
        "duration_ms": round(report.duration * 1000, 2),
    }
    if report.failed and hasattr(report, "longreprtext") and report.longreprtext:
        result["failure_reason"] = report.longreprtext.strip().splitlines()[-1]

    _test_results.append(result)


def pytest_sessionfinish(session, exitstatus):
    results = _test_results
    elapsed = round(time.time() - _session_start, 2)

    passed = sum(1 for r in results if r["status"] == "passed")
    failed = sum(1 for r in results if r["status"] == "failed")
    skipped = sum(1 for r in results if r["status"] == "skipped")

    summary = {
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "duration_seconds": elapsed,
            "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "tests": results,
    }

    out = Path("test_summary.json")
    out.write_text(json.dumps(summary, indent=2))
