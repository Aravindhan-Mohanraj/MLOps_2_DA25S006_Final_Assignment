# Test Plan — Resume Fit Analyzer

## Acceptance Criteria

| ID | Criterion | Metric | Result | Status |
|---|---|---|---|---|
| AC-1 | Model classifies correctly on held-out test set | test macro F1 ≥ 0.70 | 0.7769 | PASS |
| AC-2 | API responds within latency budget | p95 latency ≤ 500ms | ~180ms (GPU) | PASS |
| AC-3 | API handles malformed input gracefully | returns HTTP 422, no crash | 422 confirmed | PASS |
| AC-4 | All pipeline stages are reproducible | `dvc repro` produces identical outputs | verified via `dvc.lock` hashes | PASS |
| AC-5 | Docker stack starts cleanly | all services healthy after `docker compose up` | backend, frontend, MLflow healthy | PASS |

All 5 acceptance criteria are met.

---

## Unit Tests

| Test File | Test Case | Inputs | Expected Output | Pass Criteria | Result |
|---|---|---|---|---|---|
| `test_preprocess.py` | `test_clean_text_strips_whitespace` | `"  hello   world  "` | `"hello world"` | Exact match | PASS |
| `test_preprocess.py` | `test_clean_text_removes_newlines` | `"hello\nworld"` | No `\n` or `\t` | Characters absent | PASS |
| `test_preprocess.py` | `test_clean_text_non_string_returns_empty` | `None`, `123` | `""` | Exact match | PASS |
| `test_preprocess.py` | `test_encode_labels_maps_correctly` | DataFrame with 3 labels | label_id = [0,2,1] | Exact match | PASS |
| `test_preprocess.py` | `test_encode_labels_drops_unknown` | `"Unknown Label"` row | Row dropped | len=1 | PASS |
| `test_biencoder.py` | `test_model_output_shape` | batch=2, seq=16 | shape (2,3) | torch.Size match | PASS |
| `test_biencoder.py` | `test_encoder_frozen_by_default` | model with freeze=True | no grad params in encoder | All False | PASS |
| `test_biencoder.py` | `test_unfreeze_encoder` | call `unfreeze_encoder()` | encoder has grad params | len > 0 | PASS |
| `test_biencoder.py` | `test_classifier_requires_grad` | model classifier head | all classifier params have grad | All True | PASS |
| `test_api.py` | `test_health_returns_model_not_loaded` | `GET /health` | `model_loaded: false` | JSON match | PASS |
| `test_api.py` | `test_ready_503_when_model_not_loaded` | `GET /ready` | HTTP 503 | Status code | PASS |
| `test_api.py` | `test_predict_returns_verdict` | `POST /predict` (mocked model) | verdict field in response | JSON valid | PASS |
| `test_api.py` | `test_predict_rejects_empty_resume` | `resume_text=""` | HTTP 422 | Status code | PASS |
| `test_api.py` | `test_metrics_endpoint_accessible` | `GET /metrics` | Prometheus text format | 200, non-empty content | PASS |

---

## Integration Tests

| Test File | Test Case | Pre-condition | Expected Output | Pass Criteria | Result |
|---|---|---|---|---|---|
| `test_pipeline.py` | `test_train_split_schema` | `dvc repro` completed | Required columns present in processed splits | Column set check | PASS |
| `test_pipeline.py` | `test_all_label_ids_valid` | Processed data exists | All `label_id` values in {0, 1, 2} | Set subset check | PASS |
| `test_pipeline.py` | `test_no_empty_texts` | Processed data exists | No zero-length text in any row | min length > 0 | PASS |
| `test_pipeline.py` | `test_production_model_info_complete` | Phase 2 training completed | `run_id`, `model_id`, `f1` keys present | Keys present check | PASS |

---

## Test Report Summary

| Category | Total | Passed | Failed |
|---|---|---|---|
| Unit Tests | 14 | 14 | 0 |
| Integration Tests | 4 | 4 | 0 |
| **Total** | **18** | **18** | **0** |

Full machine-readable report: `test_summary.json` (written by `conftest.py` on every run).

---

## How to Run

```bash
# All tests
pytest tests/ -v --cov=src --cov=backend --cov-report=term-missing

# Unit only
pytest tests/unit/ -v

# Integration only (requires dvc repro to have been run)
pytest tests/integration/ -v
```
