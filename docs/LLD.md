# Low-Level Design — API Endpoint Specifications

## Base URL
`http://localhost:8000`

---

## POST /predict

**Purpose**: Classify a resume + job description pair.

**Request**
```json
{
  "resume_text": "string (min 10 chars) — plain text resume content",
  "job_description": "string (min 10 chars) — plain text job description"
}
```

**Response 200**
```json
{
  "verdict": "Good Fit | Potential Fit | Not Fit",
  "confidence": 0.91,
  "probabilities": {
    "Good Fit": 0.91,
    "Potential Fit": 0.07,
    "Not Fit": 0.02
  },
  "model_version": "3",
  "inference_latency_ms": 142.5
}
```

**Error Responses**

| Code | Condition |
|---|---|
| 422 | Missing fields or validation failure (resume/JD too short) |
| 503 | Model not yet loaded at startup |
| 500 | Internal inference error |

---

## GET /health

**Purpose**: Liveness probe — is the service alive?

**Response 200**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

---

## GET /ready

**Purpose**: Readiness probe — is the model loaded and ready to serve?

**Response 200**
```json
{
  "ready": true,
  "model_version": "3"
}
```

**Response 503** (model not loaded)
```json
{ "detail": "Model not ready" }
```

---

## GET /metrics

**Purpose**: Prometheus scrape endpoint.

**Response**: Prometheus text format (Content-Type: `text/plain; version=0.0.4`)

**Exposed metrics**

| Metric | Type | Labels | Description |
|---|---|---|---|
| `resume_fit_request_count_total` | Counter | `endpoint`, `verdict` | Total prediction requests |
| `resume_fit_request_latency_seconds` | Histogram | — | Inference latency |
| `resume_fit_prediction_label_total` | Counter | `label` | Predictions per label |
| `resume_fit_resume_char_length` | Histogram | — | Resume char lengths |
| `resume_fit_jd_char_length` | Histogram | — | JD char lengths |
| `resume_fit_model_load_errors_total` | Counter | — | Model load failures |

---

## GET /pipeline-status

**Purpose**: Returns pipeline completion status for the frontend pipeline visualization page.

**Response 200**
```json
{
  "stages": [
    { "stage": "Data Ingestion", "completed": true, "file": "data/raw/meta.json" },
    { "stage": "Preprocessing", "completed": true, "file": "data/processed/train.parquet" },
    { "stage": "Phase 1 Training", "completed": true, "file": "models/best_phase1_run.txt" },
    { "stage": "Phase 2 Fine-tune & Registry", "completed": true, "file": "models/production_model.txt" }
  ],
  "production_model": {
    "run_id": "abc123...",
    "model_id": "deberta-v3-small",
    "best_val_macro_f1": "0.8712",
    "test_macro_f1": "0.8543",
    "registry_name": "resume-fit-classifier",
    "stage": "Production"
  }
}
```

---

## MLflow Experiment Schema

### Phase 1 Experiment: `resume-fit-phase1-frozen`

**Params logged per run**:
`model_id`, `hf_name`, `embed_dim`, `phase`, `epochs`, `batch_size`, `head_lr`, `dropout`, `hidden_dim`, `max_resume_length`, `max_jd_length`, `train_rows`, `val_rows`, `device`

**Metrics logged per epoch** (step = epoch index):
`train_loss`, `val_accuracy`, `val_macro_f1`, `val_weighted_f1`, `val_f1_good_fit`, `val_f1_potential_fit`, `val_f1_not_fit`

**Artifacts**: `plots/confusion_matrix.png`, `metrics/classification_report.json`, `model/` (PyTorch)

---

### Phase 2 Experiment: `resume-fit-phase2-finetune`

All Phase 1 params plus: `encoder_lr`, `patience`, `test_rows`, `phase1_run_id`, `phase1_val_macro_f1`

**Additional metrics**: `test_accuracy`, `test_macro_f1`, `test_weighted_f1`, `test_f1_*`, `best_val_macro_f1`

**Model Registry**: `resume-fit-classifier` → stage `Production`
