# Test Plan — Resume Fit Analyzer

## Acceptance Criteria

| ID | Criterion | Metric |
|---|---|---|
| AC-1 | Model classifies correctly on held-out test set | test macro F1 ≥ 0.70 |
| AC-2 | API responds within latency budget | p95 latency ≤ 500ms |
| AC-3 | API handles malformed input gracefully | returns HTTP 422, no crash |
| AC-4 | All pipeline stages are reproducible | `dvc repro` produces identical outputs |
| AC-5 | Docker stack starts cleanly | all 4 services healthy after `docker compose up` |

---

## Unit Tests

| Test File | Test Case | Inputs | Expected Output | Pass Criteria |
|---|---|---|---|---|
| `test_preprocess.py` | `test_clean_text_strips_whitespace` | `"  hello   world  "` | `"hello world"` | Exact match |
| `test_preprocess.py` | `test_clean_text_removes_newlines` | `"hello\nworld"` | No `\n` or `\t` | Characters absent |
| `test_preprocess.py` | `test_clean_text_non_string_returns_empty` | `None`, `123` | `""` | Exact match |
| `test_preprocess.py` | `test_encode_labels_maps_correctly` | DataFrame with 3 labels | label_id = [0,2,1] | Exact match |
| `test_preprocess.py` | `test_encode_labels_drops_unknown` | "Unknown Label" row | Row dropped | len=1 |
| `test_biencoder.py` | `test_model_output_shape` | batch=2, seq=16 | shape (2,3) | torch.Size |
| `test_biencoder.py` | `test_encoder_frozen_by_default` | model with freeze=True | no grad params | All False |
| `test_biencoder.py` | `test_unfreeze_encoder` | call unfreeze_encoder() | has grad params | len > 0 |
| `test_biencoder.py` | `test_classifier_requires_grad` | model | classifier grads | All True |
| `test_api.py` | `test_health_returns_model_not_loaded` | GET /health | model_loaded=False | JSON match |
| `test_api.py` | `test_ready_503_when_model_not_loaded` | GET /ready | HTTP 503 | Status code |
| `test_api.py` | `test_predict_returns_verdict` | POST /predict (mocked) | verdict in response | JSON valid |
| `test_api.py` | `test_predict_rejects_empty_resume` | resume_text="" | HTTP 422 | Status code |
| `test_api.py` | `test_metrics_endpoint_accessible` | GET /metrics | Prometheus text | 200, content |

---

## Integration Tests

| Test File | Test Case | Pre-condition | Expected Output | Pass Criteria |
|---|---|---|---|---|
| `test_pipeline.py` | `test_train_split_schema` | `dvc repro` completed | Required columns present | Column set check |
| `test_pipeline.py` | `test_all_label_ids_valid` | Processed data exists | label_id in {0,1,2} | Set subset |
| `test_pipeline.py` | `test_no_empty_texts` | Processed data exists | No zero-length texts | min len > 0 |
| `test_pipeline.py` | `test_production_model_info_complete` | Phase 2 completed | run_id, model_id, f1 present | Keys present |

---

## Test Report Summary (template)

| Category | Total | Passed | Failed |
|---|---|---|---|
| Unit Tests | 14 | — | — |
| Integration Tests | 4 | — | — |
| **Total** | **18** | **—** | **—** |

*Fill in after running `pytest tests/ -v`*

---

## How to Run

```bash
# All tests
pytest tests/ -v --cov=src --cov=backend --cov-report=term-missing

# Unit only
pytest tests/unit/ -v

# Integration only (requires dvc repro)
pytest tests/integration/ -v
```
