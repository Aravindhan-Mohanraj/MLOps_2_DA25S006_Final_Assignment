# User Manual — Resume Fit Analyzer

## What This Application Does

Resume Fit Analyzer takes a resume and a job description, and tells you how well they match. It reads both documents and gives you one of three results — **Good Fit**, **Potential Fit**, or **No Fit** — along with a confidence score and a breakdown of probabilities for each category. The analysis is done by a deep learning model that has been trained on thousands of real resume and job description pairs.

---

## Step 1 — Start All the Services

Before using the application, all services need to be running. Open a terminal on the lab machine and run the following commands one by one.

**Activate the Python environment:**
```bash
cd "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
source env/bin/activate
```

**Start MLflow** (runs natively on the host — must be started before Docker Compose):
```bash
nohup env/bin/mlflow server \
  --host 0.0.0.0 \
  --port 5050 \
  --backend-store-uri "file:///media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/mlruns" \
  --default-artifact-root "file:///media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/mlruns/artifacts" \
  > logs/mlflow.log 2>&1 &
```

**Start the backend, frontend, Prometheus, and Grafana** using Docker Compose (one command starts all four):
```bash
docker compose -p resumefit4 up -d
```

This starts:
- **Backend** (FastAPI) on port **8004**
- **Frontend** (Nginx web UI) on port **3007**
- **Prometheus** (metrics collection) on port **9097**
- **Grafana** (dashboards) on port **3008**

**Start Airflow** (pipeline orchestration):
```bash
nohup airflow webserver --port 8085 > logs/airflow-webserver.log 2>&1 &
nohup airflow scheduler > logs/airflow-scheduler.log 2>&1 &
```

Wait about 30 seconds for the backend to finish loading the model before using the application.

---

## Step 2 — Open the Services in Your Browser

Once everything is running, open your browser and navigate to the following addresses:

| Service | Address | What it is |
|---|---|---|
| **Web Application** | http://localhost:3007 | The main application — upload resume and get predictions |
| **MLflow** | http://localhost:5050 | Experiment tracking and model registry |
| **Prometheus** | http://localhost:9097 | Raw metrics data |
| **Grafana** | http://localhost:3008 | Visual dashboards and charts |
| **Airflow** | http://localhost:8085 | Pipeline management and scheduling |
| **API Docs** | http://localhost:8004/docs | Interactive API documentation |

---

## Step 3 — Using the Web Application

Open **http://localhost:3007** in your browser. You will see the Resume Fit Analyzer interface with two panels — one on the left for the resume and one on the right for the job description.

### Adding Your Resume

You have two options:

**Option A — Upload a PDF:**
Click the dashed upload box on the left panel, or drag your PDF file directly onto it. The application will extract all the text from your PDF automatically within the browser. The extracted text will appear in the text area below. No PDF file is ever sent to the server — only the text is used.

**Option B — Paste text:**
Copy the text from your resume and paste it directly into the text area on the left panel.

### Adding the Job Description

Do the same on the right panel — either upload the job description as a PDF or paste the text directly.

### Getting the Result

Once both panels have text, click the **"Analyze Fit"** button at the bottom. The analysis takes about 1–2 seconds.

### Reading the Result

The result appears below the button and shows four things:

- **Verdict** — A large colored banner showing the classification. Green means Good Fit, orange means Potential Fit, and red means No Fit.
- **Confidence** — A percentage showing how certain the model is about its verdict. For example, 87% means the model is very confident in its answer.
- **Probability Bars** — Three bars showing the score for each possible category. This lets you see not just the final answer but how close the other categories were.
- **Additional Info** — The model version that was used, how long the inference took in milliseconds, and a timestamp.

---

## Step 4 — Viewing the ML Pipeline Status

Click **"Pipeline"** in the top navigation bar of the web application. This page shows the current status of the machine learning pipeline:

- **Pipeline Stages** — A visual checklist showing whether each stage has completed: Data Ingestion, Preprocessing, Phase 1 Training, and Phase 2 Fine-tuning. A green indicator means the stage is done.
- **Production Model Info** — Shows the details of the currently deployed model: the model name, its F1 score on the test set, the MLflow run ID, and the registry stage (Production).
- **Tool Links** — Quick links to open MLflow, Grafana, Prometheus, and Airflow directly in a new tab.

---

## Step 5 — Viewing Experiment Results in MLflow

Open **http://localhost:5050** in your browser.

**Experiments** shows all the training runs that have been logged. Click on `resume-fit-phase1-frozen` to see the three encoder models that were trained and compared. Click on `resume-fit-phase2-finetune` to see the final fine-tuned model run with its full metrics.

**Models** shows the model registry. Click on `resume-fit-classifier` to see the registered model versions. Version 1 is currently marked as **Production** — this is the model the application is actively using to make predictions.

Click on any run to see all the details — every parameter used during training, the metrics recorded at each epoch (loss, F1 score, accuracy), and downloadable artifacts like confusion matrix plots and classification reports.

---

## Step 6 — Viewing Live Metrics in Grafana

Open **http://localhost:3008** and log in with username `admin` and password `admin`.

Go to **Dashboards** and open **Resume Fit Analyzer — MLOps Dashboard**.

Set the time range in the top right corner to **Last 15 minutes** and set auto-refresh to **10s** so the charts update automatically.

The dashboard is divided into five sections:

**Model Overview** — Stat cards at the top showing the total number of predictions made, how many resulted in each label (Good Fit, Potential Fit, No Fit), the current model version in use, and the average inference latency.

**Prediction Distribution** — A pie chart showing the proportion of each verdict, and a line chart showing the prediction rate over time. This tells you how the model is being used.

**Latency and Performance** — Line charts for p50, p90, and p99 latency over time, a gauge for p95 latency, and a gauge for total request count. This tells you how fast the model is responding.

**Input Characteristics** — Horizontal bar charts showing the distribution of resume and job description lengths submitted by users. This is useful for detecting whether incoming data looks different from what the model was trained on.

**System Metrics** — CPU usage rate, memory (RSS) usage, file descriptors open, and Python garbage collection rate. These tell you how the server is performing at the system level.

---

## Step 7 — Viewing the Airflow Pipeline

Open **http://localhost:8085** in your browser and log in with the Airflow admin credentials.

You will see one DAG listed: **resume_fit_full_pipeline**. This is the automated pipeline that retrains the model whenever new data arrives.

Click on the DAG to see the pipeline graph. The stages run in order from left to right: check for new data → clear the trigger → download → validate → preprocess → compute feature stats → train phase 1 → train phase 2 → evaluate.

Each box shows its status — green means it completed successfully, red means it failed, and pink means it was skipped (which happens when no new data flag is present).

**To trigger the pipeline manually** (for demonstration), run this command in the terminal:
```bash
touch "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment/data/raw/new_data_arrived.flag"
```

The scheduler checks every 2 minutes. Once it picks up the flag, the full pipeline runs automatically and a new model version is registered in MLflow when it completes.
