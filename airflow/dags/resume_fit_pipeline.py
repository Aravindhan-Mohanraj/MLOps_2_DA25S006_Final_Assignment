"""
Resume Fit Analyzer — End-to-End MLOps Pipeline DAG

This DAG orchestrates the full ML pipeline triggered when new data arrives:

  Stage 1  download_data      — fetch dataset from HuggingFace Hub
  Stage 2  validate_data      — schema checks, null checks, label verification
  Stage 3  preprocess_data    — clean text, encode labels, train/val/test split
  Stage 4  feature_stats      — compute baseline statistics, log to MLflow
  Stage 5  train_phase1       — train 3 encoder variants (frozen), log to MLflow
  Stage 6  train_phase2       — fine-tune best model end-to-end, register to MLflow
  Stage 7  evaluate_model     — print final metrics from the registered model

Trigger:
  - Automatic: FileSensor watches data/raw/new_data_arrived.flag
    Drop new data into data/raw/ and create that flag file to trigger the pipeline.
  - Manual:    Click "Trigger DAG" in the Airflow UI at any time.

Schedule: @daily (runs once a day even without a trigger file)
"""

from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.sensors.filesystem import FileSensor

PROJECT_ROOT = "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
PYTHON = f"{PROJECT_ROOT}/env/bin/python"
TRIGGER_FILE = f"{PROJECT_ROOT}/data/raw/new_data_arrived.flag"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


def _remove_trigger_file():
    """Delete the trigger flag after the pipeline starts so it can be re-used."""
    p = Path(TRIGGER_FILE)
    if p.exists():
        p.unlink()


with DAG(
    dag_id="resume_fit_full_pipeline",
    description=(
        "End-to-end pipeline: data ingestion → validation → preprocessing → "
        "feature stats → phase-1 training → phase-2 fine-tuning → evaluation"
    ),
    schedule_interval="*/2 * * * *",  # check every 2 minutes for new data
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "resume-fit", "end-to-end"],
) as dag:

    # ── Gate: wait for new-data trigger file (or skip if already past schedule) ──
    wait_for_data = FileSensor(
        task_id="wait_for_new_data",
        filepath=TRIGGER_FILE,
        poke_interval=15,          # check every 15 seconds
        timeout=60 * 2,            # give up after 2 minutes (matches schedule)
        mode="reschedule",         # release worker slot while waiting
        soft_fail=True,            # continue pipeline even if no trigger file
    )

    # ── Clear trigger so the sensor resets for the next run ──────────────────
    clear_trigger = PythonOperator(
        task_id="clear_trigger_file",
        python_callable=_remove_trigger_file,
    )

    # ── Stage 1: Download ─────────────────────────────────────────────────────
    download = BashOperator(
        task_id="download_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/data/download_data.py --params params.yaml"
        ),
    )

    # ── Stage 2: Validate ─────────────────────────────────────────────────────
    validate = BashOperator(
        task_id="validate_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/data/validate.py --params params.yaml"
        ),
    )

    # ── Stage 3: Preprocess ───────────────────────────────────────────────────
    preprocess = BashOperator(
        task_id="preprocess_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/data/preprocess.py --params params.yaml"
        ),
    )

    # ── Stage 4: Feature Statistics ───────────────────────────────────────────
    feature_stats = BashOperator(
        task_id="compute_feature_stats",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/features/feature_engineering.py --params params.yaml"
        ),
    )

    # ── Stage 5: Phase 1 Training (frozen encoder, 3 models) ─────────────────
    train_phase1 = BashOperator(
        task_id="train_phase1_frozen",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/models/train_phase1.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=4),
    )

    # ── Stage 6: Phase 2 Fine-tuning + MLflow Registry ───────────────────────
    train_phase2 = BashOperator(
        task_id="train_phase2_finetune",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/models/train_phase2.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=6),
    )

    # ── Stage 7: Evaluate — print final registered model metrics ─────────────
    evaluate = BashOperator(
        task_id="evaluate_model",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} -c \""
            f"import mlflow; "
            f"mlflow.set_tracking_uri('http://localhost:5050'); "
            f"client = mlflow.tracking.MlflowClient(); "
            f"versions = client.search_model_versions(\\\"name='resume-fit-classifier'\\\"); "
            f"v = versions[0]; "
            f"run = client.get_run(v.run_id); "
            f"m = run.data.metrics; "
            f"print(f'Model v{{v.version}} | Stage: {{v.current_stage}} | "
            f"F1: {{m.get(\\\"test_macro_f1\\\", \\\"n/a\\\")}} | "
            f"Acc: {{m.get(\\\"test_accuracy\\\", \\\"n/a\\\")}}'); "
            f"\""
        ),
    )

    # ── Pipeline dependency chain ─────────────────────────────────────────────
    (
        wait_for_data
        >> clear_trigger
        >> download
        >> validate
        >> preprocess
        >> feature_stats
        >> train_phase1
        >> train_phase2
        >> evaluate
    )
