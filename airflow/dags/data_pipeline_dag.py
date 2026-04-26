"""
Airflow DAG — Data Engineering Pipeline

Stages:
  1. download_data    — fetch dataset from HuggingFace Hub
  2. validate_data    — schema + null checks
  3. preprocess_data  — clean, split, encode labels
  4. feature_stats    — compute baseline stats + log to MLflow

Schedule: @daily (re-ingests and reprocesses if upstream data changes)
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_ROOT = "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
VENV_PYTHON = f"{PROJECT_ROOT}/venv/bin/python"

default_args = {
    "owner": "mlops",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

with DAG(
    dag_id="resume_fit_data_pipeline",
    description="Download, validate, preprocess dataset and compute feature baselines",
    schedule_interval="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "data-engineering"],
) as dag:

    download = BashOperator(
        task_id="download_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{VENV_PYTHON} src/data/download_data.py --params params.yaml"
        ),
    )

    validate = BashOperator(
        task_id="validate_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{VENV_PYTHON} src/data/validate.py --params params.yaml"
        ),
    )

    preprocess = BashOperator(
        task_id="preprocess_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{VENV_PYTHON} src/data/preprocess.py --params params.yaml"
        ),
    )

    feature_stats = BashOperator(
        task_id="compute_feature_baselines",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{VENV_PYTHON} src/features/feature_engineering.py --params params.yaml"
        ),
    )

    # DVC snapshot after each step
    dvc_commit = BashOperator(
        task_id="dvc_commit_data",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PROJECT_ROOT}/venv/bin/dvc commit -f && "
            f"git add data/*.dvc data/raw.dvc data/processed.dvc dvc.lock && "
            f"git commit -m 'airflow: data pipeline run {datetime.utcnow().strftime(\"%Y-%m-%d\")}' || true"
        ),
    )

    download >> validate >> preprocess >> feature_stats >> dvc_commit
