# AI Disclosure --- Resume Fit Analyzer (Detailed)


------------------------------------------------------------------------

## 1. MLflow & Experiment Tracking

-   What is MLflow Model Registry and how does stage transition work?
-   Give me a code snippet to log metrics per epoch in MLflow using
    Python
-   How to structure nested MLflow runs for phase1 and phase2 training?
-   Give example code to register a PyTorch model to MLflow
-   How to load a model from `models:/name/Production` inside FastAPI?
-   What is the difference between artifact_uri and backend_store_uri?
-   YAML file idea for MLproject with entry points

------------------------------------------------------------------------

## 2. DVC & Pipeline

-   How does `dvc.yaml` define dependencies and outputs?
-   Give me a sample dvc.yaml for multi-stage ML pipeline
-   How to pass params.yaml values into Python scripts?
-   What is stored inside dvc.lock and how does it ensure
    reproducibility?
-   Why is my DVC stage not re-running after changes?
-   Give code snippet to read params.yaml in Python

------------------------------------------------------------------------

## 3. Airflow

-   What is the difference between DAG, task, and operator?
-   Give me a minimal DAG example with PythonOperator
-   How to trigger DAG execution based on file existence?
-   How to implement a FileSensor?
-   How to skip downstream tasks conditionally?
-   How to run shell commands (like dvc repro) inside Airflow?

------------------------------------------------------------------------

## 4. Docker & System Setup

-   Give me a basic Dockerfile for FastAPI app
-   How does docker-compose networking work between services?
-   Why can't one container reach another by localhost?
-   How to expose ports properly in docker-compose?
-   Give example docker-compose.yml for backend + frontend + monitoring
-   How to debug container crash on startup?

------------------------------------------------------------------------

## 5. Backend (FastAPI)

-   What is Pydantic and how does request validation work?
-   Give me a FastAPI endpoint example with POST request
-   How to return custom HTTP status codes?
-   How to handle exceptions globally in FastAPI?
-   Give snippet to measure request latency in API
-   How to structure a production-ready FastAPI project?

------------------------------------------------------------------------

## 6. Frontend (Heavy AI Assistance)

-   Give me a simple HTML + CSS layout for two-column UI
-   How to call backend API using fetch() in JavaScript?
-   Give snippet to handle JSON response and update UI
-   How to create dynamic progress bars using CSS/JS?
-   How to show loading spinner while API call is running?
-   How to integrate PDF.js to extract text from PDF in browser?
-   How to handle file upload and drag-drop UI?

(Note: Majority of frontend UI was created using AI assistance and then
adapted.)

------------------------------------------------------------------------

## 7. Transformers & Model

-   What is a bi-encoder vs cross-encoder?
-   Give PyTorch code snippet for classifier head
-   How to freeze encoder layers in HuggingFace model?
-   How to unfreeze model layers for fine-tuning?
-   What is attention mask and why is it needed?
-   How to combine embeddings for sentence pair tasks?

------------------------------------------------------------------------

## 8. PyTorch Training

-   Give me training loop example in PyTorch
-   How to implement early stopping?
-   How to compute macro F1 score in training loop?
-   What is gradient clipping and why is it used?
-   How to use GPU if available in PyTorch?

------------------------------------------------------------------------

## 9. Pytest & Testing

-   Give example unit test for text preprocessing function
-   How to mock model prediction in API test?
-   How to test FastAPI endpoints using TestClient?
-   What is fixture in pytest?
-   How to measure code coverage with pytest?

------------------------------------------------------------------------

## 10. Monitoring (Prometheus & Grafana)

-   What is Prometheus and how does scraping work?
-   Give code snippet to expose metrics in FastAPI
-   What metrics should I track for ML inference?
-   How to create histogram metric for latency?
-   How to connect Prometheus to Grafana?

------------------------------------------------------------------------

## 11. Nginx & Frontend Serving

-   What is reverse proxy and why use Nginx?
-   Give sample nginx.conf to route frontend to backend
-   How to serve static files using Nginx?
-   Why do I get CORS errors and how to fix?

------------------------------------------------------------------------

## 12. General Debugging & Linux

-   Why am I getting permission denied on /media path?
-   How to check open ports in Linux?
-   How to kill process running on a port?
-   How to debug Python import errors?
-   How to fix environment dependency conflicts?

------------------------------------------------------------------------

