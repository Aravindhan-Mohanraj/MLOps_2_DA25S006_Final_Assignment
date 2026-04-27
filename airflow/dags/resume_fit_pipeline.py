"""
Resume Fit Analyzer — End-to-End MLOps Pipeline DAG

Trigger:
  - Automatic: FileSensor watches data/raw/new_data_arrived.flag
    Drop new data into data/raw/ and create that flag file to trigger the pipeline.
  - Manual:    Click "Trigger DAG" in the Airflow UI at any time.

Behaviour:
  - If NO flag file exists  → entire pipeline is skipped (no wasted compute)
  - If flag file IS present → full pipeline runs: ingest → validate →
    preprocess → feature stats → train phase 1 → train phase 2 → evaluate
    New data always triggers a full retrain so the model stays up to date.
"""

from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator, ShortCircuitOperator

PROJECT_ROOT = "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
PYTHON       = f"{PROJECT_ROOT}/env/bin/python"
TRIGGER_FILE = f"{PROJECT_ROOT}/data/raw/new_data_arrived.flag"
MLFLOW_URI   = "http://localhost:5050"
MODEL_NAME   = "resume-fit-classifier"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


def _new_data_flag_exists() -> bool:
    """Return True only when a new-data trigger flag is present in data/raw/."""
    exists = Path(TRIGGER_FILE).exists()
    if exists:
        print(f"New data flag detected: {TRIGGER_FILE}. Starting pipeline.")
    else:
        print("No new data flag found. Pipeline skipped for this cycle.")
    return exists


def _remove_trigger_file():
    """Delete the trigger flag so the next run starts clean."""
    p = Path(TRIGGER_FILE)
    if p.exists():
        p.unlink()
        print(f"Trigger file removed: {TRIGGER_FILE}")


def _print_model_metrics():
    """Print the newly registered model metrics from MLflow after training."""
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        print("No model versions found in MLflow registry.")
        return
    v = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]
    run = client.get_run(v.run_id)
    m = run.data.metrics
    print("=" * 50)
    print(f"  Model   : {MODEL_NAME}")
    print(f"  Version : {v.version}")
    print(f"  Stage   : {v.current_stage}")
    print(f"  F1      : {m.get('test_macro_f1', 'n/a')}")
    print(f"  Accuracy: {m.get('test_accuracy', 'n/a')}")
    print(f"  Run ID  : {v.run_id}")
    print("=" * 50)


with DAG(
    dag_id="resume_fit_full_pipeline",
    description=(
        "New data in data/raw/ triggers full pipeline: "
        "ingest → validate → preprocess → feature stats → train → evaluate"
    ),
    schedule_interval="*/2 * * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "resume-fit", "end-to-end"],
) as dag:

    # ── Gate: only proceed when new data has arrived ──────────────────────────
    check_new_data = ShortCircuitOperator(
        task_id="check_new_data_flag",
        python_callable=_new_data_flag_exists,
    )

    # ── Remove flag so the sensor resets for the next batch ───────────────────
    clear_trigger = PythonOperator(
        task_id="clear_trigger_file",
        python_callable=_remove_trigger_file,
    )

    # ── Stage 1: Download only if raw data does not already exist ────────────
    # In production, new data would be dropped directly into data/raw/ as a
    # new parquet file. The download step is only for the very first run when
    # there is no data at all. Subsequent triggers use the data already present.
    download = BashOperator(
        task_id="download_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"if [ -f data/raw/train.parquet ]; then "
            f"  echo 'Raw data already exists — skipping download, using existing data.'; "
            f"else "
            f"  echo 'No raw data found — downloading from HuggingFace...' && "
            f"  '{PYTHON}' src/data/download_data.py --params params.yaml; "
            f"fi"
        ),
    )

    # ── Stage 2: Validate schema, labels, nulls ───────────────────────────────
    validate = BashOperator(
        task_id="validate_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"'{PYTHON}' src/data/validate.py --params params.yaml"
        ),
    )

    # ── Stage 3: Clean, encode, split ─────────────────────────────────────────
    preprocess = BashOperator(
        task_id="preprocess_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"'{PYTHON}' src/data/preprocess.py --params params.yaml"
        ),
    )

    # ── Stage 4: Compute baseline feature statistics → MLflow ─────────────────
    feature_stats = BashOperator(
        task_id="compute_feature_stats",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"'{PYTHON}' src/features/feature_engineering.py --params params.yaml"
        ),
    )

    # ── Stage 5: Train 3 encoder variants with frozen weights ─────────────────
    train_phase1 = BashOperator(
        task_id="train_phase1_frozen",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"'{PYTHON}' src/models/train_phase1.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=4),
    )

    # ── Stage 6: Fine-tune best model end-to-end, register to MLflow ──────────
    train_phase2 = BashOperator(
        task_id="train_phase2_finetune",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"'{PYTHON}' src/models/train_phase2.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=6),
    )

    # ── Stage 7: Print final metrics for the new model version ────────────────
    evaluate = PythonOperator(
        task_id="evaluate_model",
        python_callable=_print_model_metrics,
    )

    # ── Pipeline chain ────────────────────────────────────────────────────────
    (
        check_new_data
        >> clear_trigger
        >> download
        >> validate
        >> preprocess
        >> feature_stats
        >> train_phase1
        >> train_phase2
        >> evaluate
    )
