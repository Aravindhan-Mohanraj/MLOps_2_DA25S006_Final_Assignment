# Architecture — Resume Fit Analyzer

![Architecture Diagram](architecture_diagram.png)

---

## 1. User Side Flow

### Input

The user opens the web application in their browser. The interface presents two panels side by side — one for the resume and one for the job description. For each panel, the user has two options:

- **Drag and Drop a PDF** — the browser uses PDF.js, a client-side JavaScript library, to extract the text from the PDF entirely within the browser. The PDF file itself is never sent to the server. Only the extracted plain text is used.
- **Paste Text directly** — the user copies and pastes the resume or job description text into the text area.

Once both texts are ready, the user clicks the **"Analyze Fit"** button.

### Request

The browser sends a `POST /predict` request to the Backend API (FastAPI) with the resume text and job description as a JSON body. This is a standard HTTP REST call — the frontend has no direct access to the model or any Python code.

### Response

The backend processes the request and returns a JSON response in approximately **150–200ms**. The browser then renders the result as:

- A **verdict banner** — Good Fit (green), Potential Fit (orange), or No Fit (red)
- A **confidence score** — the probability of the predicted class (e.g., 87.3%)
- **Probability bars** — scores for all three classes side by side
- **Additional info** — model version, inference time in milliseconds, and timestamp

---

## 2. Application Architecture

### Frontend (Nginx Container — port 3007)

The frontend is built with plain **HTML, CSS, and JavaScript** — no framework. It is packaged into a Docker container and served by **Nginx** as static files on port 3007.

Responsibilities:
- Renders the prediction UI (`index.html`) and pipeline visualization page (`pipeline.html`)
- Handles PDF text extraction entirely in the browser using **PDF.js** — no server upload required
- Calls the backend REST API using `fetch()` for predictions and pipeline status
- Displays results dynamically without page reload

The frontend is strictly decoupled from the backend — it only knows the backend's address and the API contract. No model code or business logic exists on the frontend.

---

### Backend (FastAPI Container — port 8004)

The backend is a Python application built with **FastAPI**, running inside a Docker container on port 8004.

**On startup**, the backend connects to the MLflow Model Registry and loads the `Production` stage model into memory (GPU if available, otherwise CPU). It stays loaded for the lifetime of the container — no per-request model loading.

**On each request**, two steps happen:

**Step 1 — Pydantic Validation**
The incoming request is validated against the `PredictRequest` schema. Both `resume_text` and `job_description` must be present and at least 10 characters. If validation fails, FastAPI automatically returns HTTP 422 with field-level error details — no inference is attempted.

**Step 2 — Bi-Encoder Inference Pipeline**

The validated texts go through the following steps:

1. Both resume text and job description are independently **tokenized** and passed through the same **Encoder** (`all-MiniLM-L6-v2`), producing two 384-dimensional embedding vectors.
2. The two embeddings are **combined** using four operations: concatenation, difference, element-wise product, and the raw embeddings themselves — forming a single rich representation vector.
3. This combined vector is passed through the **Classifier Head** — two linear layers with ReLU activation and Dropout — producing three output scores.
4. The highest score determines the **verdict**: Good Fit, Potential Fit, or No Fit.

**Metrics Collected** (on every request):
- Request count (by endpoint and verdict)
- Latency (p50, p95, p99)
- Verdict distribution (per label)
- Input lengths (resume and JD character counts)
- Error count

These are exposed on the `GET /metrics` endpoint in Prometheus format.

---

### MLflow Server (native process — port 5050)

MLflow runs natively on the host machine using the project's Python virtual environment (`env/`). It is started with `nohup` before the Docker stack so it is ready when the backend container initialises.

The backend container connects to MLflow via the hostname `mlflow`, which is resolved through a Docker `extra_hosts` entry that maps `mlflow` to the host machine's Docker gateway IP (`172.25.0.1`). This means the backend uses `http://mlflow:5050` internally — the same URI the training pipeline writes into MLflow — without needing to know the host IP explicitly.

MLflow runs natively rather than in Docker because the `mlruns/` directory contains artifact URIs with absolute host paths. Keeping MLflow native means those paths remain valid without any remapping tricks.

MLflow handles two responsibilities:

1. **Experiment Tracking** — during training, every run logs its hyperparameters, per-epoch metrics (loss, F1, accuracy), artifacts (confusion matrix, classification report), and the model checkpoint.
2. **Model Registry** — the best trained model is registered under `resume-fit-classifier` at stage `Production`. The backend always loads from this registry at startup, so promoting a new model version in MLflow is the only step needed to deploy a new model — no code change or redeployment required.

---

### Monitoring Stack

**Prometheus (port 9097)** scrapes the backend's `/metrics` endpoint every 10 seconds and stores the time-series data locally.

**Grafana (port 3008)** connects to Prometheus as a data source and displays live dashboards with five sections:
- Model overview (total predictions, label counts, model version)
- Prediction distribution (pie chart and rate over time)
- Latency and performance (p50/p90/p99 lines, p95 gauge)
- Input characteristics (resume and JD length distributions)
- System metrics (CPU usage, RSS memory, file descriptors)

---

### Data & Model Pipeline (DVC + Airflow)

**DVC Pipeline** runs the 6-stage training pipeline in order:

| Stage | What it does |
|---|---|
| `download` | Fetches dataset from HuggingFace Hub, saves as Parquet in `data/raw/` |
| `validate` | Checks schema, labels, null rates — aborts if data quality fails |
| `preprocess` | Cleans text, encodes labels, splits into train/val/test (70/15/15) |
| `feature_stats` | Computes text length statistics, logs to MLflow as drift baseline |
| `train_phase1` | Trains classifier head on 3 frozen encoders, logs all runs to MLflow |
| `train_phase2` | Fine-tunes best encoder end-to-end, registers model to MLflow Production |

DVC tracks the content hash of every input and output file in `dvc.lock`. Only stages whose inputs have changed are re-run. The full pipeline can be reproduced with a single command: `dvc repro`.

**Airflow** (`resume_fit_full_pipeline` DAG, schedule: every 2 minutes) orchestrates when the pipeline runs:

```
check_flag → clear_flag → download → validate → preprocess →
feature_stats → train_phase1 → train_phase2 → evaluate
```

The trigger mechanism: when a file named `new_data_arrived.flag` is dropped into `data/raw/`, the next Airflow check detects it and kicks off the full pipeline. If no flag exists, the entire DAG is skipped — no wasted compute. New data always triggers a full retrain so the Production model stays current.

---

### Infrastructure (Docker)

Four services run as Docker containers managed by Docker Compose. Two services run natively on the host:

| Service | Container / Process | Port | How Started |
|---|---|---|---|
| Backend (FastAPI) | `resumefit4-backend-1` | 8004 | `docker compose up` |
| Frontend (Nginx) | `resumefit4-frontend-1` | 3007 | `docker compose up` |
| Grafana | `resumefit4-grafana-1` | 3008 | `docker compose up` |
| Prometheus | `resumefit4-prometheus-1` | 9097 | `docker compose up` |
| MLflow Server | native process | 5050 | `nohup mlflow server` |
| Airflow Webserver | native process | 8085 | `nohup airflow webserver` |

The four Docker Compose services share an internal bridge network (`resume_fit_net`). Prometheus scrapes the backend at `backend:8000` using the Docker service name — both containers are on the same network so this resolves correctly. The Nginx reverse proxy likewise forwards requests from the browser to `backend:8000` over the same bridge network.

The backend reaches MLflow (which runs on the host) via a Docker `extra_hosts` entry that maps the hostname `mlflow` to the Docker gateway IP `172.25.0.1`. This allows the backend to use `http://mlflow:5050` — the same URI recorded in the MLflow registry — without hardcoding an IP.

MLflow runs natively because the `mlruns/` directory stores artifact URIs as absolute host paths. Running MLflow on the host keeps those paths valid without remapping.

Airflow runs natively on the host using the project's virtual environment (`env/`) because its DAG tasks execute the full ML training pipeline — PyTorch, DVC, transformers — which requires all training dependencies. Packaging this into a Docker image would duplicate the entire environment unnecessarily.

---

## Loose Coupling

The frontend and backend are strictly independent:
- The frontend is a static HTML/JS bundle — it has no Python dependency and no model access whatsoever.
- All communication happens exclusively through REST API calls (`POST /predict`, `GET /health`, etc.).
- The backend URL is configured in `frontend/nginx.conf` as a reverse proxy — changing the backend address requires only a config change, not a code change.
- Both are independently containerised with separate Dockerfiles and separate entries in `docker-compose.yml`.
