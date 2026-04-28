# Low-Level Design — Resume Fit Analyzer

## Base URL

| Environment | URL |
|---|---|
| Internal (Docker network) | `http://backend:8000` |
| External (host machine browser) | `http://localhost:8004` |

All examples below use `http://localhost:8004`.

---

## Software Paradigm & Code Style

- **Paradigm**: Mixed OO + functional. Pydantic `BaseModel` subclasses define strict request/response schemas (OO). All endpoint handler functions are stateless async functions (functional). The model loader (`backend/app/model.py`) encapsulates model state in module-level variables, accessed through getter functions.
- **Code style**: PEP 8, enforced by `flake8` (max line length 120). Auto-formatted with `black`. All API schemas include `Field()` descriptions for auto-generated OpenAPI documentation (available at `http://localhost:8004/docs`).

---

## Logging

Logging is implemented at two levels in the backend:

1. **Uvicorn access logs** — emitted to stdout for every request:
   ```
   INFO:     127.0.0.1:52341 - "POST /predict HTTP/1.1" 200 OK
   ```
   Captured by Docker and viewable with `docker logs resumefit4-backend-1`.

2. **Application logs** — Python `logging` module used in `backend/app/model.py` for model load events:
   ```
   INFO  Model loaded: resume-fit-classifier version 1 (all-MiniLM-L6-v2)
   ERROR Model load failed: <exception message>
   ```

Pipeline script logs (training progress, epoch metrics) are captured by Airflow as task-level logs, viewable in the Airflow UI at `http://localhost:8085`.

---

## Exception Handling

| Scenario | Handler | HTTP Response |
|---|---|---|
| `resume_text` or `job_description` shorter than 10 chars | Pydantic `Field(min_length=10)` — FastAPI raises `RequestValidationError` | `422 Unprocessable Entity` with field-level error detail |
| Either field missing from request body | Pydantic required field validation | `422 Unprocessable Entity` |
| Model not yet loaded at startup | `is_loaded()` guard in `/predict` | `503 Service Unavailable` — `"Model not loaded yet"` |
| `/ready` called before model is ready | Explicit `HTTPException(503)` | `503 Service Unavailable` — `"Model not ready"` |
| Unexpected inference exception | `try/except Exception` wrapping `model.predict()` | `500 Internal Server Error` — exception message in detail |
| MLflow model load failure at startup | Caught in `model.load_model()`, sets `_loaded = False` | Server stays alive; `/health` reports `model_loaded: false` |

---

## API Endpoints

### POST /predict

**Purpose**: Classify a (resume, job description) pair.

**Request body** (`application/json`)

| Field | Type | Constraints | Description |
|---|---|---|---|
| `resume_text` | string | min_length=10, required | Plain-text resume content |
| `job_description` | string | min_length=10, required | Plain-text job description |

```json
{
  "resume_text": "Senior Python engineer with 5 years ML experience...",
  "job_description": "We are looking for an ML Engineer proficient in PyTorch..."
}
```

**Response 200** (`application/json`)

| Field | Type | Description |
|---|---|---|
| `verdict` | string | One of: `"Good Fit"`, `"Potential Fit"`, `"No Fit"` |
| `confidence` | float [0.0–1.0] | Probability of the predicted class |
| `probabilities` | object | Score for all three classes |
| `model_version` | string | MLflow model version used |
| `inference_latency_ms` | float | End-to-end inference time in milliseconds |

```json
{
  "verdict": "Good Fit",
  "confidence": 0.91,
  "probabilities": {
    "Good Fit": 0.91,
    "Potential Fit": 0.07,
    "No Fit": 0.02
  },
  "model_version": "1",
  "inference_latency_ms": 142.5
}
```

**Error responses**

| Code | Condition | Body |
|---|---|---|
| `422` | Missing field or field shorter than 10 chars | `{"detail": [{"loc": [...], "msg": "...", "type": "..."}]}` |
| `503` | Model not yet loaded | `{"detail": "Model not loaded yet"}` |
| `500` | Internal inference error | `{"detail": "<exception message>"}` |

---

### GET /health

**Purpose**: Liveness probe — is the service process alive?

**Response 200**

| Field | Type | Description |
|---|---|---|
| `status` | string | Always `"ok"` when service is alive |
| `model_loaded` | boolean | Whether the model has finished loading |

```json
{ "status": "ok", "model_loaded": true }
```

> Note: HTTP 200 is returned even when `model_loaded` is `false` — the process is alive but not yet ready. Use `/ready` for readiness gating.

---

### GET /ready

**Purpose**: Readiness probe — is the model loaded and ready to serve traffic?

**Response 200**

| Field | Type | Description |
|---|---|---|
| `ready` | boolean | `true` when model is loaded |
| `model_version` | string or null | MLflow model version |

```json
{ "ready": true, "model_version": "1" }
```

**Response 503** (model not loaded)
```json
{ "detail": "Model not ready" }
```

---

### GET /metrics

**Purpose**: Prometheus scrape endpoint. Returns all instrumentation metrics.

**Response**: Prometheus text exposition format  
**Content-Type**: `text/plain; version=0.0.4; charset=utf-8`

**Exposed metrics**

| Metric name | Type | Labels | Description |
|---|---|---|---|
| `resume_fit_request_count_total` | Counter | `endpoint`, `verdict` | Total prediction requests by endpoint and verdict |
| `resume_fit_request_latency_seconds` | Histogram | — | End-to-end inference latency (buckets: 0.05s–10s) |
| `resume_fit_prediction_label_total` | Counter | `label` | Prediction count per label class |
| `resume_fit_resume_char_length` | Histogram | — | Character length of submitted resumes |
| `resume_fit_jd_char_length` | Histogram | — | Character length of submitted job descriptions |
| `resume_fit_model_load_errors_total` | Counter | — | Number of model load failures at startup |

---

### GET /pipeline-status

**Purpose**: Returns current pipeline stage completion status for the frontend pipeline visualization page.

**Response 200**

```json
{
  "stages": [
    { "stage": "Data Ingestion",            "completed": true, "file": "data/raw/meta.json" },
    { "stage": "Preprocessing",             "completed": true, "file": "data/processed/train.parquet" },
    { "stage": "Phase 1 Training",          "completed": true, "file": "models/best_phase1_run.txt" },
    { "stage": "Phase 2 Fine-tune & Registry", "completed": true, "file": "models/production_model.txt" }
  ],
  "production_model": {
    "run_id": "61e507e7fd3a45ff97c68d73187bdcaf",
    "model_id": "all-MiniLM-L6-v2",
    "best_val_macro_f1": "0.7920",
    "test_macro_f1": "0.7769",
    "registry_name": "resume-fit-classifier",
    "stage": "Production"
  }
}
```

> `completed` is determined by file existence on disk. `production_model` is populated from `models/production_model.txt`.

---

## MLflow Experiment Schema

### Phase 1 Experiment: `resume-fit-phase1-frozen`

**Params logged per run**

| Parameter | Example value |
|---|---|
| `model_id` | `all-MiniLM-L6-v2` |
| `hf_name` | `all-MiniLM-L6-v2` |
| `embed_dim` | `384` |
| `phase` | `1` |
| `epochs` | `3` |
| `batch_size` | `32` |
| `head_lr` | `1e-3` |
| `dropout` | `0.3` |
| `hidden_dim` | `256` |
| `max_resume_length` | `256` |
| `max_jd_length` | `128` |
| `train_rows` | `4368` |
| `val_rows` | `936` |
| `device` | `cuda` |

**Metrics logged per epoch** (step = epoch index)

`train_loss`, `val_accuracy`, `val_macro_f1`, `val_weighted_f1`, `val_f1_good_fit`, `val_f1_potential_fit`, `val_f1_not_fit`

**Artifacts**: `plots/confusion_matrix.png`, `metrics/classification_report.json`, `model/` (PyTorch checkpoint)

---

### Phase 2 Experiment: `resume-fit-phase2-finetune`

All Phase 1 params, plus:

| Additional Parameter | Description |
|---|---|
| `encoder_lr` | Learning rate for encoder layers (`2e-5`) |
| `patience` | Early stopping patience (3 epochs) |
| `test_rows` | Size of held-out test set |
| `phase1_run_id` | MLflow run ID of the best Phase 1 model |
| `phase1_val_macro_f1` | Validation F1 of the selected Phase 1 model |

**Additional metrics**: `test_accuracy`, `test_macro_f1`, `test_weighted_f1`, `test_f1_good_fit`, `test_f1_potential_fit`, `test_f1_not_fit`, `best_val_macro_f1`

**Model Registry**: registered as `resume-fit-classifier` at stage `Production`

---

## CORS Policy

The backend allows all origins (`*`), all methods, and all headers via `fastapi.middleware.cors.CORSMiddleware`. This is intentional for the lab environment — the frontend Nginx container and browser both need unrestricted access. In a production deployment this would be restricted to the frontend domain.

---

## Startup Behaviour

MLflow must be started natively on the host before running Docker Compose, because the backend connects to MLflow at startup. Docker Compose then starts the backend, frontend, Prometheus, and Grafana in a single command. The backend has no `depends_on` constraint for MLflow — it is the operator's responsibility to ensure MLflow is running first.

The backend container resolves the hostname `mlflow` via a Docker `extra_hosts` entry pointing to the host gateway IP (`172.25.0.1`). This lets the backend use `http://mlflow:5050` consistently — the same URI written into the MLflow registry during training.

1. MLflow starts natively on the host at port 5050.
2. `docker compose -p resumefit4 up -d` starts backend, frontend, Prometheus, and Grafana.
3. On backend startup: `model_module.load_model()` is called — connects to `http://mlflow:5050` (resolved via `extra_hosts` to the host gateway), fetches the `Production` stage model, loads weights into GPU/CPU memory.
4. `/health` returns `model_loaded: false` and `/ready` returns HTTP 503 during the load window (typically 15–30 seconds).
5. Once loaded, all endpoints serve normally.
6. There is no graceful shutdown hook — the model is simply garbage-collected when the process exits.
