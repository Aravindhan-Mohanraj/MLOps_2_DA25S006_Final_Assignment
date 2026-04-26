# High-Level Design — Resume Fit Analyzer

## Problem Statement
A hiring system that classifies a (resume, job description) pair as **Good Fit**, **Potential Fit**, or **Not Fit** using a fine-tuned bi-encoder transformer model, exposed via a REST API and monitored in real time.

## Design Goals
1. Strict loose coupling — frontend and backend communicate only via REST
2. Full MLOps lifecycle: data versioning → experiment tracking → model registry → monitoring
3. Reproducibility — any run is reproducible from its Git commit hash + MLflow run ID
4. No cloud dependency — fully on-premise with GPU acceleration

---

## Component Overview

### 1. Data Layer
- **Source**: HuggingFace `cnamuangtoun/resume-job-description-fit`
- **Storage**: Parquet files in `data/raw/` and `data/processed/` — versioned with DVC
- **Validation**: Schema check (required columns), null-rate check, label set check — pipeline aborts if failed
- **Splits**: Stratified train/val/test (70/15/15)

### 2. Feature Engineering
- Character-length statistics (mean, std, percentiles) computed on training data
- Stored as MLflow artifact and JSON baseline file
- Used later for data drift detection via Prometheus

### 3. ML Model

**Architecture: Bi-Encoder + Classifier Head**

```
resume_text  →  Encoder (HuggingFace)  →  emb_r  [D]
jd_text      →  Encoder (HuggingFace)  →  emb_j  [D]

combined = [emb_r | emb_j | |emb_r - emb_j| | emb_r * emb_j]  [4D]

head: Linear(4D, 256) → ReLU → Dropout(0.3) → Linear(256, 3) → softmax
```

**Phase 1 (frozen encoder)**: Trains classifier head only across 3 candidate encoders:
- `all-MiniLM-L6-v2` (384-dim, fast baseline)
- `roberta-base` (768-dim, strong general)
- `microsoft/deberta-v3-small` (768-dim, best text-pair)

All 3 runs logged to MLflow experiment `resume-fit-phase1-frozen`.

**Phase 2 (full fine-tune)**: Best Phase 1 model's encoder unfrozen. Differential learning rates: encoder=2e-5, head=1e-3. Early stopping on val macro F1. Best checkpoint registered to MLflow Model Registry → Production.

### 4. Inference Backend (FastAPI)
- Loads Production model from MLflow Model Registry at startup
- Stateless — one model instance, thread-safe for concurrent requests
- Exposes Prometheus metrics: latency histogram, label counters, char-length histograms

### 5. Monitoring
- **Prometheus** scrapes `/metrics` every 10s
- **Grafana** shows: request rate, p95 latency, label distribution, char-length distributions (for drift detection)
- **Alert rule**: error rate > 5% → fire alert (configurable in Grafana)

### 6. Orchestration
- **DVC** — `dvc repro` runs the 6-stage pipeline; `dvc.lock` tracks hashes of all deps/outputs
- **Airflow** — `data_pipeline_dag` (@daily) and `training_dag` (@weekly)

---

## Design Rationale

| Decision | Rationale |
|---|---|
| Bi-Encoder over cross-encoder | Independent encodings allow caching; scales to batch inference |
| Parquet over CSV | Typed schema, fast reads, DVC-compatible |
| MLflow Model Registry | Single source of truth for the Production model; backend always pulls from `models:/resume-fit-classifier/Production` |
| Prometheus + Grafana over custom logging | Industry standard; zero-code dashboards; alert integration |
| 4-combination features `[r,j,\|r-j\|,r*j]` | Captures similarity and difference — standard for sentence-pair classification |
