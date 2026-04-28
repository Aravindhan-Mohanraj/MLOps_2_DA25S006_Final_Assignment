# High-Level Design — Resume Fit Analyzer

## Problem Statement

A hiring system that classifies a (resume, job description) pair as **Good Fit**, **Potential Fit**, or **No Fit** using a fine-tuned bi-encoder transformer model, exposed via a REST API and monitored in real time.

## Design Goals

1. **Strict loose coupling** — frontend and backend communicate only via REST API; they are independently deployable containers with no shared code.
2. **Full MLOps lifecycle** — data versioning → experiment tracking → model registry → serving → monitoring.
3. **Reproducibility** — any training run is fully reproducible from its Git commit hash + MLflow run ID + `dvc.lock`.
4. **No cloud dependency** — fully on-premise with GPU acceleration; all services run on the lab machine.

---

## Software Paradigm

The codebase uses a **mixed paradigm**:

- **Object-Oriented (OO)** where stateful entities are modelled: the `BiEncoderClassifier` PyTorch model class (`src/models/biencoder.py`) encapsulates the encoder, projection head, and forward pass. The FastAPI application (`backend/app/`) uses class-based Pydantic schemas for strict input/output contracts.
- **Functional** for all pipeline scripts (`download_data.py`, `preprocess.py`, `validate.py`, `feature_engineering.py`, `train_phase1.py`, `train_phase2.py`) — each is a pure function chain with no global mutable state, making them independently testable and DVC-compatible.

This separation ensures the pipeline scripts are reentrant (DVC can call them in any order) while the model itself benefits from PyTorch's class-based module system.

---

## Code Style & Standards

- **PEP 8** coding style enforced via `flake8` (max line length 120, ignores E501/W503).
- **Black** auto-formatter (line length 120) used for consistent formatting across all Python files.
- **isort** for consistent import ordering (stdlib → third-party → local).
- CI (`github/workflows/ci.yml`) runs `flake8` and `black --check` on every push, rejecting non-conforming code.

---

## Logging Strategy

Logging is implemented at three levels:

1. **API access logs** — Uvicorn emits structured access logs for every HTTP request (method, path, status code, response time) to stdout, captured by Docker.
2. **Inference logs** — the `/predict` endpoint logs model version, input lengths, and inference latency via Python's `logging` module.
3. **Pipeline logs** — each DVC stage script prints structured progress lines (e.g. `[phase1] Training model: roberta-base`, `epoch 1/3 | train_loss=0.98 | val_macro_f1=0.35`). Airflow captures these as task logs viewable in the Airflow UI at `http://localhost:8085`.
4. **Experiment logs** — all training params, per-epoch metrics, and artifacts are logged to MLflow (viewable at `http://localhost:5050`).

---

## Exception Handling Strategy

Exception handling is implemented at every system boundary:

| Layer | Mechanism |
|---|---|
| API input validation | Pydantic `Field(min_length=10)` — FastAPI automatically returns HTTP 422 with field-level error detail for invalid input |
| Model not loaded | `is_loaded()` guard in `/predict` returns HTTP 503 before attempting inference |
| Inference failure | `try/except Exception` in `/predict` converts unexpected errors to HTTP 500 with message |
| Readiness probe | `/ready` raises HTTP 503 if model is not yet loaded, preventing traffic before warm-up |
| Data validation | `validate.py` checks required columns, null rates, and label set — raises `SystemExit(1)` to abort the DVC pipeline if data quality fails |
| Model loading | `backend/app/model.py` catches MLflow registry errors and sets `_loaded = False`, allowing `/health` to report the failure without crashing the server |

---

## Component Overview

### 1. Data Layer
- **Source**: HuggingFace `cnamuangtoun/resume-job-description-fit`
- **Storage**: Parquet files in `data/raw/` and `data/processed/` — versioned with DVC; content hashes stored in `dvc.lock`
- **Validation**: Schema check (required columns), null-rate check (< 5%), label set check (`{Good Fit, Potential Fit, No Fit}`) — pipeline aborts if any check fails
- **Splits**: Stratified train/val/test (70/15/15) with fixed random seed for reproducibility

### 2. Feature Engineering
- Character-length statistics (mean, std, min, max, percentiles) computed on resume and JD fields of training data
- Stored as MLflow artifact (`feature_baseline_stats.json`) and as `artifacts/feature_baseline_stats.json`
- These baseline stats serve as the reference for detecting data drift via Prometheus input-length histograms in production

### 3. ML Model

**Architecture: Bi-Encoder + Classifier Head**

```
resume_text  →  Tokeniser  →  Encoder (HuggingFace)  →  emb_r  [D]
jd_text      →  Tokeniser  →  Encoder (HuggingFace)  →  emb_j  [D]

combined = [ emb_r | emb_j | |emb_r − emb_j| | emb_r ⊙ emb_j ]   [4D]

head: Linear(4D → 256) → ReLU → Dropout(0.3) → Linear(256 → 3) → Softmax
```

**Phase 1 (frozen encoder):** Trains only the classifier head across 3 candidate encoders:
- `all-MiniLM-L6-v2` — 384-dim, 22M params, fast baseline
- `roberta-base` — 768-dim, 125M params, strong general language understanding
- `microsoft/deberta-v3-small` — 768-dim, 142M params, state-of-the-art for text-pair tasks

All 3 runs logged to MLflow experiment `resume-fit-phase1-frozen`. Best model selected by highest `val_macro_f1`.

**Phase 2 (end-to-end fine-tune):** Best Phase 1 encoder unfrozen. Differential learning rates applied: encoder `lr=2e-5`, classifier head `lr=1e-3`. Early stopping on `val_macro_f1` with patience 3. Best checkpoint registered to MLflow Model Registry at stage `Production`.

### 4. Inference Backend (FastAPI)
- Loads the `Production` stage model from `models:/resume-fit-classifier/Production` at startup via the `lifespan` context manager
- Stateless — single model instance shared across requests; thread-safe because PyTorch inference does not mutate model weights
- Validates all input via Pydantic before reaching inference code
- Exposes Prometheus metrics: request count, latency histogram, label counters, input character-length histograms

### 5. Frontend
- Static HTML + vanilla JavaScript served by Nginx
- Two pages: `index.html` (predict interface) and `pipeline.html` (pipeline visualisation)
- PDF text extraction via PDF.js (client-side, no server upload)
- Communicates with backend exclusively via `fetch()` REST calls — no shared code with backend

### 6. Monitoring
- **Prometheus** scrapes `/metrics` every 10 seconds from the backend
- **Grafana** (port 3008) shows 5 dashboard sections: prediction totals, label distribution, p50/p90/p95 latency, input length histograms, system metrics (CPU, RSS memory)
- Input length histograms serve as a proxy for data drift — deviations from baseline stats are visually apparent

### 7. Orchestration

**DVC** — `dvc repro` runs the 6-stage pipeline in dependency order; `dvc.lock` records content hashes of all inputs and outputs, ensuring any stage is only re-run when its inputs change.

**Airflow** — DAG `resume_fit_full_pipeline` (schedule: `*/2 * * * *`, Airflow UI at port 8085):
- Triggered by the presence of `data/raw/new_data_arrived.flag`
- If the flag is absent, the entire pipeline is skipped (no wasted compute)
- If the flag is present: `check_flag` → `clear_flag` → `download` (skipped if data exists) → `validate` → `preprocess` → `feature_stats` → `train_phase1` → `train_phase2` → `evaluate`
- New data always triggers a full retrain to keep the model current

---

## Design Rationale

| Decision | Rationale |
|---|---|
| Bi-Encoder over cross-encoder | Independent encodings allow caching of resume/JD representations; scales to batch inference without quadratic complexity |
| Parquet over CSV | Typed schema enforced at read time; 3–5× faster reads; DVC-compatible columnar format |
| MLflow Model Registry | Single source of truth for Production model; backend always loads from `models:/resume-fit-classifier/Production` — model updates require no code change or redeployment |
| Prometheus + Grafana over custom dashboards | Industry standard; zero-code dashboard creation; built-in alerting; scrape-based model decouples monitoring from application code |
| 4-combination features `[r, j, |r−j|, r⊙j]` | Captures both absolute semantics and relative similarity/difference — standard approach for sentence-pair classification tasks |
| Pydantic schemas for API I/O | Compile-time validated request/response contracts; automatic OpenAPI documentation generation; field-level error messages on validation failure |
| Stratified splits with fixed seed | Ensures equal class representation in val/test sets; reproducible across reruns |
| DVC for data versioning | Enables `dvc repro` for one-command pipeline reproduction; `dvc.lock` provides a cryptographic audit trail of all data and model files |
| Airflow over cron | Visual DAG monitoring, per-task logs, retry logic, and task-level failure visibility — critical for a multi-stage ML pipeline |
| Docker Compose for packaging | Identical dev/prod environments; service isolation; single `docker compose up` command starts the backend, frontend, Prometheus, and Grafana together |
| MLflow runs natively (not in Docker) | MLflow artifact URIs are stored as absolute host paths in `mlruns/`; running MLflow natively keeps those paths valid without any remapping. The backend reaches it via `extra_hosts: mlflow:172.25.0.1` (Docker gateway) so the URI `http://mlflow:5050` works from inside the container |
| Airflow runs natively (not in Docker) | Airflow DAG tasks execute the full ML training pipeline (PyTorch, DVC, transformers) — all training dependencies are already in `env/`; duplicating them into a Docker image adds complexity with no benefit |
| Prometheus in Docker Compose (bridge network) | prometheus.yml targets `backend:8000` using the Docker service name; both Prometheus and the backend are on the same bridge network (`resume_fit_net`) so service-name DNS resolution works without host networking |
