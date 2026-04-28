# DA5402 MLOps - Final Assignment
## ***DA25S006 - Aravindhan Mohanraj***

---
# **SmartHire: AI Resume Matcher**
---
## Problem Statement

Manually screening resumes against job descriptions is time-consuming and inconsistent. This project builds an end-to-end MLOps system that automatically classifies a (resume, job description) pair as **Good Fit**, **Potential Fit**, or **No Fit** using a fine-tuned transformer model — served via a REST API, monitored in real time, and retrained automatically when new data arrives.

---

## Objective

Build a production-grade MLOps pipeline that covers the full lifecycle:
- **Data versioning** with DVC
- **Experiment tracking and model registry** with MLflow
- **Automated retraining** with Airflow
- **Containerised serving** with FastAPI + Docker
- **Live monitoring** with Prometheus and Grafana


---

## Project Structure

```
MLOps_2_DA25S006_Final_Assignment/
├── airflow/
│   ├── dags/
│   │   └── resume_fit_pipeline.py   # Airflow DAG — full pipeline orchestration
│   └── airflow.cfg                  # Airflow configuration
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app — endpoints and lifespan
│   │   ├── model.py                 # MLflow model loader
│   │   ├── metrics.py               # Prometheus instrumentation
│   │   └── schemas.py               # Pydantic request/response schemas
│   └── Dockerfile
├── frontend/
│   ├── index.html                   # Predict UI
│   ├── pipeline.html                # Pipeline status page
│   ├── app.js                       # Frontend logic and API calls
│   ├── style.css
│   └── nginx.conf                   # Nginx reverse proxy config
├── src/
│   ├── data/
│   │   ├── download_data.py         # Stage 1 — fetch dataset from HuggingFace
│   │   ├── validate.py              # Stage 2 — schema and quality checks
│   │   └── preprocess.py            # Stage 3 — clean, encode, split
│   ├── features/
│   │   └── feature_engineering.py  # Stage 4 — baseline statistics for drift
│   ├── models/
│   │   ├── biencoder.py             # BiEncoderClassifier model definition
│   │   ├── train_phase1.py          # Stage 5 — frozen encoder training
│   │   ├── train_phase2.py          # Stage 6 — end-to-end fine-tuning
│   │   └── evaluate.py              # Final model evaluation
│   └── utils/
│       └── mlflow_tracker.py        # MLflow logging helpers
├── monitoring/
│   ├── prometheus.yml               # Prometheus scrape config
│   └── grafana/
│       ├── dashboards/
│       │   └── resume_fit.json      # Grafana dashboard (23 panels)
│       └── provisioning/            # Auto-provisioned datasource and folder
├── tests/                           # Pytest test suite (18 tests)
├── docs/                            # Architecture, HLD, LLD, user manual
├── models/                          # Output model metadata files
├── docker-compose.yml               # Backend, Frontend, Prometheus, Grafana
├── dvc.yaml                         # DVC pipeline stage definitions
├── dvc.lock                         # DVC content hashes (reproducibility)
├── params.yaml                      # All hyperparameters (single source of truth)
├── MLproject                        # MLflow project entry points
├── requirements.txt                 # Python dependencies
└── scripts/
    └── setup_env.sh                 # One-time environment setup script
```

---

## Key Files

| File | Purpose |
|---|---|
| `dvc.yaml` | Defines the 6-stage pipeline (download → validate → preprocess → feature_stats → train_phase1 → train_phase2). `dvc repro` runs the whole thing. |
| `params.yaml` | Single source of truth for all hyperparameters — model IDs, learning rates, batch sizes, splits. DVC tracks changes here to decide which stages to re-run. |
| `airflow/dags/resume_fit_pipeline.py` | Airflow DAG that watches for a trigger flag file and runs the full pipeline automatically when new data arrives. |
| `backend/app/main.py` | FastAPI application — exposes `/predict`, `/health`, `/ready`, `/metrics`, `/pipeline-status`. |
| `backend/app/model.py` | Loads the Production-stage model from MLflow registry at startup. |
| `backend/app/metrics.py` | Prometheus counters and histograms for prediction counts, latency, input lengths, and system health. |
| `src/models/biencoder.py` | PyTorch model class — dual encoder + classifier head. |
| `src/models/train_phase1.py` | Trains classifier head only (encoder frozen) across 3 candidate encoders. |
| `src/models/train_phase2.py` | Unfreezes the best encoder and fine-tunes end-to-end with early stopping. |
| `monitoring/grafana/dashboards/resume_fit.json` | Pre-built 23-panel Grafana dashboard covering model metrics, latency, input characteristics, and system health. |
| `docker-compose.yml` | Starts backend, frontend, Prometheus, and Grafana in a single command. |
| `scripts/setup_env.sh` | One-time script to create the virtualenv, install PyTorch (CUDA 12.1), requirements, and Airflow. |

---

## What the Application Does


The **Resume Fit Analyzer** is a web application that tells you how well a resume matches a job description.

1. Open the web UI at `http://localhost:3007`
2. On the left panel — upload your resume as a PDF or paste the text directly
3. On the right panel — paste the job description text
4. Click **"Analyze Fit"**
5. The result appears in under 200ms:
   - **Verdict** — Good Fit (green), Potential Fit (orange), or No Fit (red)
   - **Confidence score** — probability of the predicted class
   - **Probability bars** — scores for all three classes
   - **Model info** — version number, inference latency, timestamp

PDF text extraction happens entirely in the browser using PDF.js — no file is ever sent to the server.

---

## Model Architecture

### Bi-Encoder + Classifier Head

```
resume_text  →  Tokeniser  →  Encoder  →  emb_r  [384-dim]
jd_text      →  Tokeniser  →  Encoder  →  emb_j  [384-dim]

combined = [ emb_r | emb_j | |emb_r − emb_j| | emb_r ⊙ emb_j ]   [1536-dim]

Classifier Head:
  Linear(1536 → 256) → ReLU → Dropout(0.3) → Linear(256 → 3) → Softmax
```

Both resume and job description are independently encoded and then combined using four operations — concatenation, difference, element-wise product, and raw embeddings. This captures both absolute semantics and relative similarity between the two texts.

### Transformer Used

**`sentence-transformers/all-MiniLM-L6-v2`** — a lightweight 22M parameter model producing 384-dimensional sentence embeddings. Selected over `roberta-base` and `microsoft/deberta-v3-small` based on best validation macro-F1 in Phase 1.

### Two-Phase Training

**Phase 1 — Frozen Encoder (experiment: `resume-fit-phase1-frozen`)**
- The encoder weights are frozen; only the classifier head is trained
- All 3 candidate encoders are trained separately (3 MLflow runs)
- Hyperparameters: 3 epochs, batch size 32, head lr = 1e-3
- Best encoder selected by `val_macro_f1`

**Phase 2 — End-to-End Fine-Tuning (experiment: `resume-fit-phase2-finetune`)**
- Best Phase 1 encoder is unfrozen
- Differential learning rates: encoder lr = 2e-5, head lr = 1e-3
- Early stopping with patience 3 on `val_macro_f1`
- Best checkpoint registered to MLflow Model Registry at stage **Production**

### Performance on Test Set

| Metric | Value |
|---|---|
| Test Macro F1 | **0.7821** |
| Best Val Macro F1 | 0.7879 |
| Encoder | all-MiniLM-L6-v2 |
| Inference Latency | ~190–210ms (CPU) |

> This is an MLOps assignment — the primary goal was building the full end-to-end pipeline infrastructure. Model accuracy was not the main focus and was not heavily tuned.

---

## How to Run

### Prerequisites

- Linux machine with CUDA-capable GPU (recommended) or CPU
- Docker and Docker Compose installed
- Python 3.11

### Step 1 — One-Time Environment Setup

```bash
cd "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
bash scripts/setup_env.sh
source env/bin/activate
```

### Step 2 — Run the Training Pipeline (first time)

```bash
dvc repro
```

This runs all 6 stages in order and registers the best model to MLflow at stage `Production`. Skip this step if models already exist in `mlruns/`.

### Step 3 — Start MLflow (native, must run before Docker Compose)

```bash
cd "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
source env/bin/activate
mkdir -p logs
nohup env/bin/mlflow server \
  --host 0.0.0.0 --port 5050 \
  --backend-store-uri "file:///media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/mlruns" \
  --default-artifact-root "file:///media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/mlruns/artifacts" \
  > logs/mlflow.log 2>&1 &
```

### Step 4 — Start Docker Services

```bash
docker compose -p resumefit4 up -d
```

Starts: **Backend** (8004), **Frontend** (3007), **Prometheus** (9097), **Grafana** (3008).

Wait ~30 seconds for the backend to load the model from MLflow.

### Step 5 — Start Airflow

```bash
AIRFLOW_HOME="/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/airflow" \
  nohup env/bin/airflow webserver --port 8085 > logs/airflow-webserver.log 2>&1 &

AIRFLOW_HOME="/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/airflow" \
  nohup env/bin/airflow scheduler > logs/airflow-scheduler.log 2>&1 &
```

### Step 6 — Verify Everything is Running

```bash
curl http://localhost:8004/health
```

Expected: `{"status":"ok","model_loaded":true}`

### Service URLs

| Service | URL | Credentials |
|---|---|---|
| Web Application | http://localhost:3007 | — |
| Backend API Docs | http://localhost:8004/docs | — |
| MLflow UI | http://localhost:5050 | — |
| Grafana | http://localhost:3008 | admin / admin |
| Prometheus | http://localhost:9097 | — |
| Airflow | http://localhost:8085 | admin / admin |

### Step 7 — Use the Application

1. Open **http://localhost:3007**
2. Upload a resume PDF or paste resume text in the left panel
3. Paste the job description in the right panel
4. Click **"Analyze Fit"** — result appears in under 200ms


### Step 8 — View Metrics in Grafana

1. Open **http://localhost:3008** → login with `admin / admin`
2. Go to **Dashboards → Browse → Resume Fit folder**
3. Open **"Resume Fit Analyzer — MLOps Dashboard"**
4. Set time range to **Last 15 minutes**, auto-refresh to **10s**

The dashboard has 5 sections:
- **Model Overview** — total predictions, per-label counts, P95 latency, error count
- **Prediction Activity** — pie chart (label distribution) + prediction rate over time
- **Latency & Performance** — p50/p90/p99 latency lines + P95 gauge
- **Input Characteristics** — resume and JD length distributions (data drift proxy)
- **System Health** — CPU usage, memory RSS, file descriptors, GC rate

### Step 9 — Trigger Automated Retraining

Drop the trigger flag to simulate new data arriving:

```bash
touch "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/data/raw/new_data_arrived.flag"
```

Within 2 minutes, Airflow picks up the flag and runs the full pipeline automatically:
`check_flag → clear_flag → download → validate → preprocess → feature_stats → train_phase1 → train_phase2 → evaluate`

The new model is registered to MLflow at stage `Production`. The backend loads it on next restart — no code change or redeployment required.

---

## MLOps Components Summary

| Component | Tool | Purpose |
|---|---|---|
| Data versioning | DVC | Tracks all data and model files by content hash; `dvc repro` reruns only changed stages |
| Experiment tracking | MLflow | Logs all hyperparameters, per-epoch metrics, artifacts, and model checkpoints |
| Model registry | MLflow | Registers best model at `Production` stage; backend always loads from registry |
| Pipeline orchestration | Airflow | Watches for new data flag and triggers full retraining pipeline |
| Serving | FastAPI + Docker | Stateless REST API; model loaded once at startup |
| Containerisation | Docker Compose | Backend, Frontend, Prometheus, Grafana in isolated containers |
| Monitoring | Prometheus + Grafana | Scrapes `/metrics` every 10s; 23-panel live dashboard |
| CI | GitHub Actions | Runs `flake8`, `black --check`, and `pytest` on every push |

---

## Documentation

Detailed documentation is available in the `docs/` folder:

- [`docs/architecture.md`](docs/architecture.md) — Full system architecture
- [`docs/HLD.md`](docs/HLD.md) — High-Level Design
- [`docs/LLD.md`](docs/LLD.md) — Low-Level Design and API reference
- [`docs/user_manual.md`](docs/user_manual.md) — Step-by-step user guide
- [`docs/test_plan.md`](docs/test_plan.md) — Test plan and results
