# Architecture — Resume Fit Analyzer

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          USER BROWSER                                    │
│   ┌──────────────────────┐   ┌──────────────────────────┐               │
│   │  index.html (Analyze) │   │  pipeline.html (Viz)     │               │
│   └──────────┬───────────┘   └──────────────────────────┘               │
└──────────────┼──────────────────────────────────────────────────────────┘
               │ REST (HTTP/JSON)
               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     DOCKER COMPOSE SERVICES                              │
│                                                                          │
│  ┌──────────────────┐    ┌──────────────────┐    ┌───────────────────┐  │
│  │  Frontend        │    │  Backend         │    │  MLflow Server    │  │
│  │  Nginx :3000     │───▶│  FastAPI :8000   │───▶│  :5000            │  │
│  └──────────────────┘    │  /predict        │    │  - Experiment     │  │
│                          │  /health         │    │    tracking       │  │
│                          │  /ready          │    │  - Model Registry │  │
│                          │  /metrics        │    └───────────────────┘  │
│                          │  /pipeline-status│                            │
│                          └────────┬─────────┘                            │
│                                   │ scrape                               │
│  ┌──────────────────┐    ┌────────▼─────────┐                           │
│  │  Grafana :3001   │◀───│  Prometheus :9090 │                          │
│  │  NRT dashboards  │    │  metrics store    │                           │
│  └──────────────────┘    └───────────────────┘                          │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│                       MLOPS PIPELINE (DVC + Airflow)                     │
│                                                                          │
│  HuggingFace Hub                                                         │
│       │                                                                  │
│       ▼                                                                  │
│  [download] ──▶ [validate] ──▶ [preprocess] ──▶ [feature_stats]         │
│       │                              │                   │               │
│  data/raw/                   data/processed/      MLflow (metrics)       │
│  (DVC cached)                (DVC cached)                                │
│                                      │                                   │
│                              [train_phase1] ──▶ MLflow exp (3 runs)      │
│                                      │                                   │
│                              [train_phase2] ──▶ MLflow Registry          │
│                                      │           (Production)            │
│                              models/production_model.txt                 │
│                                                                          │
│  Airflow schedules: data_pipeline_dag (@daily)                           │
│                     training_dag (@weekly)                               │
└─────────────────────────────────────────────────────────────────────────┘
```

## Block Descriptions

| Block | Technology | Role |
|---|---|---|
| Frontend | HTML/JS + Nginx | Single-page UI for resume upload + JD input. Calls backend via REST. |
| Backend | FastAPI + Uvicorn | Inference API. Loads Production model from MLflow registry. Exposes Prometheus metrics. |
| MLflow Server | MLflow 2.x | Tracks experiments (params, metrics, artifacts). Hosts Model Registry. |
| Prometheus | Prometheus 2.x | Scrapes `/metrics` from backend every 10s. Stores time-series. |
| Grafana | Grafana 10.x | Visualises Prometheus data in NRT dashboards. |
| DVC | DVC 3.x | Versions data and pipeline stages. `dvc repro` reruns any stale stage. |
| Airflow | Airflow 2.9 | Orchestrates daily data pipeline and weekly retraining. |
| GitHub Actions | GH Actions | CI: lint (flake8), format (black), unit + integration tests, Docker build on every push. |
