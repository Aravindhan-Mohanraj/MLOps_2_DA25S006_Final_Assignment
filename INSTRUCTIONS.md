# Resume Fit Analyzer — End-to-End Run Guide

This guide walks you through starting and using the full Resume Fit Analyzer stack from scratch. Follow every step in order.

---

## What This App Does

The Resume Fit Analyzer takes a resume (PDF or plain text) and a job description, and classifies the pair as one of:
- **Good Fit** — strong match
- **Potential Fit** — partial match
- **No Fit** — poor match

It uses a Bi-Encoder deep learning model trained on real resume-JD pairs, served via FastAPI, with full MLOps tooling: DVC for data versioning, MLflow for experiment tracking, Prometheus for metrics, and Grafana for dashboards.

---

## Architecture at a Glance

```
[Your Laptop Browser]
        │  SSH tunnel
        ▼
[Lab Machine 10.17.66.200]
  ├── MLflow Server        (port 5050)  — experiment tracking + model registry
  ├── FastAPI Backend      (port 8004)  — model inference API
  ├── Frontend (Nginx)     (port 3010)  — web UI
  ├── Prometheus           (port 9097)  — metrics collection
  └── Grafana              (port 3008)  — dashboards
```

---

## Prerequisites

- SSH access to the lab machine at `10.17.66.200` with username `lab`
- A terminal on your laptop (Mac: Terminal / Windows: PowerShell or Git Bash)
- A web browser

---

## Step 1 — SSH into the Lab Machine

Open a terminal on your **laptop** and run:

```bash
ssh lab@10.17.66.200
```

---

## Step 2 — Navigate to the Project

```bash
cd "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
```

> All commands from this point onwards are run on the **lab machine terminal**.

---

## Step 3 — Activate the Python Environment

```bash
source env/bin/activate
```

You should see `(env)` appear at the start of your terminal prompt.

---

## Step 4 — Start the MLflow Tracking Server

MLflow tracks all training experiments and hosts the model registry. Start it as a background process:

```bash
nohup env/bin/mlflow server \
  --host 0.0.0.0 \
  --port 5050 \
  --backend-store-uri "file:///media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/mlruns" \
  --default-artifact-root "file:///media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/mlruns/artifacts" \
  > mlruns/mlflow_5050.log 2>&1 &

echo "MLflow PID: $!"
```

Verify it is running:

```bash
curl http://localhost:5050/health
```

Expected output: `OK`

---

## Step 5 — Verify the Trained Model Exists in the Registry

The model was already trained and registered during the project setup. Confirm it is available:

```bash
python3 -c "
import mlflow
mlflow.set_tracking_uri('http://localhost:5050')
client = mlflow.tracking.MlflowClient()
versions = client.search_model_versions(\"name='resume-fit-classifier'\")
for v in versions:
    print(f'Model: {v.name}  |  Version: {v.version}  |  Stage: {v.current_stage}')
"
```

Expected output:
```
Model: resume-fit-classifier  |  Version: 1  |  Stage: Production
```

If you see this, the model is ready. Skip to Step 6.

**If the model is missing**, re-run the training pipeline:

```bash
dvc repro
```

This runs all pipeline stages automatically: data download → validation → preprocessing → feature stats → phase 1 training → phase 2 fine-tuning → model registration.

---

## Step 6 — Build the Docker Images

Build the backend and frontend images (only needed once, or after code changes):

```bash
# Backend (~5 min — downloads PyTorch CPU)
docker compose -p resumefit4 build backend

# Frontend (~1 min — lightweight nginx image)
docker compose -p resumefit4 build frontend
```

---

## Step 7 — Start All Docker Services

```bash
docker compose -p resumefit4 up -d
```

This starts:
- **Backend** (FastAPI inference API) on internal port 8000 → host port **8004**
- **Frontend** (Nginx web UI) on host port **3007**

Wait about 30 seconds for the backend to load the model from MLflow.

Check the backend has loaded:

```bash
curl http://localhost:8004/health
```

Expected output: `{"status":"ok","model_loaded":true}`

---

## Step 8 — Start Prometheus (Metrics Collector)

Prometheus runs with host networking so it can scrape the backend directly:

```bash
docker run -d \
  --name prom_host \
  --network host \
  -v "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  prom/prometheus:v2.51.0 \
  --config.file=/etc/prometheus/prometheus.yml \
  --storage.tsdb.path=/prometheus \
  --web.listen-address=:9097 \
  --web.enable-lifecycle
```

Verify:

```bash
curl http://localhost:9097/-/healthy
```

Expected: `Prometheus Server is Healthy.`

---

## Step 9 — Start Grafana (Dashboards)

```bash
docker run -d \
  --name grafana_rf4 \
  --network resumefit4_resume_fit_net \
  -p 3008:3000 \
  -e GF_SECURITY_ADMIN_USER=admin \
  -e GF_SECURITY_ADMIN_PASSWORD=admin \
  -v "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/monitoring/grafana/provisioning:/etc/grafana/provisioning:ro" \
  -v "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/monitoring/grafana/dashboards:/var/lib/grafana/dashboards:ro" \
  grafana/grafana:10.4.0
```

---

## Step 10 — Start the Fixed Frontend

The default frontend container is on port 3007. Use this improved version on port 3010 (fixes No Fit bar color and API routing):

```bash
docker build -f frontend/Dockerfile -t resumefit-frontend-v3 . && \
docker run -d --name frontend_v3 -p 3010:3000 resumefit-frontend-v3
```

---

## Step 11 — Add the Prometheus Data Source in Grafana

This connects Grafana to Prometheus so dashboards have live data.

```bash
curl -s -X POST http://localhost:3008/api/datasources \
  -u admin:admin \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Prometheus-Live",
    "type": "prometheus",
    "access": "proxy",
    "url": "http://172.22.0.1:9097",
    "isDefault": false
  }'
```

---

## Step 12 — Open SSH Tunnel on Your Laptop

**Open a new terminal on your laptop** and run this single command:

```bash
ssh -L 8004:localhost:8004 \
    -L 3010:localhost:3010 \
    -L 9097:localhost:9097 \
    -L 3008:localhost:3008 \
    -L 5050:localhost:5050 \
    lab@10.17.66.200
```

Keep this terminal open the entire time. Closing it disconnects all services.

---

## Step 13 — Access the Services in Your Browser

| Service | URL | Purpose |
|---|---|---|
| **Web App (Frontend)** | http://localhost:3010 | Upload resume + paste JD → get prediction |
| **API Swagger UI** | http://localhost:8004/docs | Interactive API documentation |
| **MLflow UI** | http://localhost:5050 | View training experiments and model registry |
| **Prometheus** | http://localhost:9097 | Query raw metrics |
| **Grafana** | http://localhost:3008 | Visual dashboards (login: admin / admin) |

---

## How to Use the Web App

1. Open **http://localhost:3010**
2. Either drag-and-drop a PDF resume, or paste resume text in the left box
3. Paste the job description in the right box
4. Click **Analyze Fit**
5. The result shows:
   - **Verdict** — Good Fit / Potential Fit / No Fit with color coding
   - **Confidence** — how certain the model is
   - **Probability bars** — score for each class
   - **Model version** and **inference latency**

---

## How to View MLflow Experiments

1. Open **http://localhost:5050**
2. Click **Experiments** in the top nav
   - `resume-fit-phase1-frozen` — Phase 1: three encoder models trained with frozen weights
   - `resume-fit-phase2-finetune` — Phase 2: best model fine-tuned end-to-end
3. Click **Models** in the top nav
   - `resume-fit-classifier` → Version 1 → **Production** stage
   - Click the run link to see all logged params, metrics, and artifacts

---

## How to Query Prometheus Metrics

Open **http://localhost:9097**, type a query in the expression box, and click **Execute**:

| Query | What It Shows |
|---|---|
| `resume_fit_prediction_label_total` | Total predictions per label |
| `rate(resume_fit_request_count_total[5m])*60` | Requests per minute |
| `1000*histogram_quantile(0.95, rate(resume_fit_request_latency_seconds_bucket[5m]))` | p95 latency in ms |
| `process_resident_memory_bytes{job="resume_fit_backend"}` | Backend memory usage |
| `rate(process_cpu_seconds_total{job="resume_fit_backend"}[1m])` | CPU usage rate |

Switch to the **Graph** tab to see values over time.

---

## How to View the Grafana Dashboard

1. Open **http://localhost:3008**
2. Login: `admin` / `admin`
3. Go to **Dashboards → Resume Fit Analyzer — MLOps Dashboard**
4. Set the time range (top right) to **Last 15 minutes**
5. Set auto-refresh to **10s**

The dashboard has 5 sections:
- **Model Overview** — stat cards for total predictions, counts per label, model version, latency
- **Prediction Distribution** — pie chart + prediction rate over time
- **Latency & Performance** — p50/p90/p99 latency lines, p95 gauge, request count gauge
- **Input Characteristics** — resume and JD length distributions (horizontal bar)
- **System Metrics** — CPU, memory (RSS), file descriptors, Python GC rate

---

## Verifying Everything Works (Quick Smoke Test)

Run this from the lab machine terminal:

```bash
# Health check
curl http://localhost:8004/health

# Ready check (confirms model is loaded)
curl http://localhost:8004/ready

# Test prediction via API
curl -X POST http://localhost:8004/predict \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Senior Python developer with 5 years of ML engineering. Proficient in PyTorch, Docker, MLflow, and Kubernetes.",
    "job_description": "Looking for an ML Engineer with Python and PyTorch experience to deploy models to production."
  }'
```

Expected prediction response:
```json
{
  "verdict": "Good Fit",
  "confidence": 0.72,
  "probabilities": {"Good Fit": 0.72, "Potential Fit": 0.26, "No Fit": 0.01},
  "model_version": "1",
  "inference_latency_ms": 200.0
}
```

---

## Checking Service Status at Any Time

From the lab machine terminal:

```bash
# Show all running containers
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

# Backend logs (model loading, requests)
docker logs resumefit4-backend-1 --tail 20

# Prometheus targets (are they UP?)
curl -s http://localhost:9097/api/v1/targets | python3 -m json.tool | grep -E '"health"|"scrapeUrl"'
```

---

## DVC Pipeline Reference

If you need to re-run any stage of the data/training pipeline:

```bash
# Re-run everything from scratch
dvc repro

# Re-run a specific stage only
dvc repro train_phase2

# Show pipeline DAG
dvc dag

# Show what changed
dvc status
```

Pipeline stages in order:
1. `download` — downloads dataset from HuggingFace
2. `validate` — checks labels and data quality
3. `preprocess` — tokenises and splits train/val/test
4. `feature_stats` — logs feature statistics to MLflow
5. `train_phase1` — trains 3 encoder models with frozen weights, logs to MLflow
6. `train_phase2` — fine-tunes the best model end-to-end, registers to MLflow Production

---

## Port Reference (This Lab Machine)

> These ports are non-standard because the default ports (8000, 3000, 5000, 9090) were already occupied by other users on the shared lab machine.

| Service | Host Port | Why Non-Standard |
|---|---|---|
| MLflow | 5050 | System MLflow on 5000 |
| FastAPI Backend | 8004 | Port 8000/8001/8002/8003 occupied |
| Frontend (Web UI) | 3010 | Ports 3000–3009 occupied |
| Prometheus | 9097 | Ports 9090–9096 occupied |
| Grafana | 3008 | — |

---

## Troubleshooting

**"Failed to fetch" on the frontend**
→ Make sure the SSH tunnel is open and you are using port **3010**, not 3007 or 3009.

**Backend health returns model_loaded: false**
→ Wait 30–60 seconds after starting. The model loads from MLflow on startup. Check logs: `docker logs resumefit4-backend-1 --tail 30`

**Prometheus shows targets as "down"**
→ Confirm the backend is healthy first. If using a different backend port, update `monitoring/prometheus.yml` and restart Prometheus.

**Grafana panels show "No data"**
→ Set the time range to "Last 15 minutes". Make sure at least one prediction has been made from the frontend or via the API.

**Port already in use when starting a container**
→ Check `ss -tlnp | grep :<port>` to see what is using it. Pick a different host port in the `docker run -p` or `docker compose` command.

**MLflow server not responding**
→ Check if it is running: `curl http://localhost:5050/health`. If not, re-run Step 4.
