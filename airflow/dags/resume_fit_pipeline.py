"""
Resume Fit Analyzer — End-to-End MLOps Pipeline DAG

Trigger:
  - Automatic: FileSensor watches data/raw/new_data_arrived.flag
    Drop new data into data/raw/ and create that flag file to trigger the pipeline.
  - Manual:    Click "Trigger DAG" in the Airflow UI at any time.

Smart behaviour:
  - If raw data already exists AND no new flag → skips download (uses existing data)
  - If a Production model already exists in MLflow → skips training, just prints metrics
  - This makes the DAG safe to trigger repeatedly without wasting hours on retraining
"""

from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.sensors.filesystem import FileSensor

PROJECT_ROOT = "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
PYTHON       = f"{PROJECT_ROOT}/env/bin/python"
TRIGGER_FILE = f"{PROJECT_ROOT}/data/raw/new_data_arrived.flag"
RAW_DATA     = f"{PROJECT_ROOT}/data/raw/train.parquet"
MLFLOW_URI   = "http://localhost:5050"
MODEL_NAME   = "resume-fit-classifier"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}


# ── Smart check functions ─────────────────────────────────────────────────────

def _new_data_flag_exists() -> bool:
    """Return True only if the trigger flag file is present (new data arrived)."""
    return Path(TRIGGER_FILE).exists()


def _should_train() -> bool:
    """Return True only if no Production model exists in MLflow yet."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_URI)
        client = mlflow.tracking.MlflowClient()
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        prod = [v for v in versions if v.current_stage == "Production"]
        if prod:
            print(f"Production model already exists (v{prod[0].version}). Skipping training.")
            return False
        print("No Production model found. Training will run.")
        return True
    except Exception as e:
        print(f"Could not check MLflow: {e}. Will proceed with training.")
        return True


def _remove_trigger_file():
    """Delete the trigger flag after the pipeline starts."""
    p = Path(TRIGGER_FILE)
    if p.exists():
        p.unlink()
        print(f"Trigger file removed: {TRIGGER_FILE}")


def _print_model_metrics():
    """Print current Production model metrics from MLflow."""
    import mlflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    prod = [v for v in versions if v.current_stage == "Production"]
    if not prod:
        print("No Production model found in MLflow.")
        return
    v = prod[0]
    run = client.get_run(v.run_id)
    m = run.data.metrics
    print("=" * 50)
    print(f"  Model : {MODEL_NAME}")
    print(f"  Version   : {v.version}")
    print(f"  Stage     : {v.current_stage}")
    print(f"  F1 (macro): {m.get('test_macro_f1', 'n/a')}")
    print(f"  Accuracy  : {m.get('test_accuracy', 'n/a')}")
    print(f"  Run ID    : {v.run_id}")
    print("=" * 50)


# ── DAG definition ────────────────────────────────────────────────────────────

with DAG(
    dag_id="resume_fit_full_pipeline",
    description=(
        "Smart end-to-end pipeline: detects new data → validates → preprocesses → "
        "trains only if needed → evaluates. Skips stages that are already up to date."
    ),
    schedule_interval="*/2 * * * *",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "resume-fit", "end-to-end"],
) as dag:

    # ── Gate: only proceed if new data flag exists ────────────────────────────
    check_new_data = ShortCircuitOperator(
        task_id="check_new_data_flag",
        python_callable=_new_data_flag_exists,
        ignore_downstream_trigger_rules=False,
    )

    # ── Clear trigger so next run resets ─────────────────────────────────────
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

    # ── Gate: skip training if Production model already exists ────────────────
    check_model = ShortCircuitOperator(
        task_id="check_if_training_needed",
        python_callable=_should_train,
        ignore_downstream_trigger_rules=False,
    )

    # ── Stage 5: Phase 1 Training ─────────────────────────────────────────────
    train_phase1 = BashOperator(
        task_id="train_phase1_frozen",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/models/train_phase1.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=4),
    )

    # ── Stage 6: Phase 2 Fine-tuning ──────────────────────────────────────────
    train_phase2 = BashOperator(
        task_id="train_phase2_finetune",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PYTHON} src/models/train_phase2.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=6),
    )

    # ── Stage 7: Evaluate — always runs, shows current model metrics ──────────
    evaluate = PythonOperator(
        task_id="evaluate_model",
        python_callable=_print_model_metrics,
        trigger_rule="none_failed_min_one_success",
    )

    # ── Pipeline chain ────────────────────────────────────────────────────────
    (
        check_new_data
        >> clear_trigger
        >> download
        >> validate
        >> preprocess
        >> feature_stats
        >> check_model
        >> train_phase1
        >> train_phase2
        >> evaluate
    )
