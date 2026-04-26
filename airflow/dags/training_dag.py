"""
Airflow DAG — Model Training Pipeline

Stages:
  1. train_phase1   — frozen encoder, 3 models logged to MLflow
  2. train_phase2   — fine-tune best model, register to MLflow Model Registry
  3. dvc_commit     — snapshot model artifacts with DVC

Trigger: manual (or @weekly for scheduled retraining)
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

PROJECT_ROOT = "/media/lab/My Book/MLOps_2_DA25S006_Final_Assignment"
VENV_PYTHON = f"{PROJECT_ROOT}/venv/bin/python"

default_args = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
}

with DAG(
    dag_id="resume_fit_training_pipeline",
    description="Phase 1 (frozen) + Phase 2 (fine-tune) training with MLflow experiment tracking",
    schedule_interval="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "training"],
) as dag:

    phase1 = BashOperator(
        task_id="train_phase1_frozen",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"CUDA_VISIBLE_DEVICES=0 {VENV_PYTHON} src/models/train_phase1.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=4),
    )

    phase2 = BashOperator(
        task_id="train_phase2_finetune",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"CUDA_VISIBLE_DEVICES=0 {VENV_PYTHON} src/models/train_phase2.py --params params.yaml"
        ),
        execution_timeout=timedelta(hours=6),
    )

    dvc_commit = BashOperator(
        task_id="dvc_commit_models",
        bash_command=(
            f"cd '{PROJECT_ROOT}' && "
            f"{PROJECT_ROOT}/venv/bin/dvc commit -f && "
            f"git add models.dvc dvc.lock && "
            f"git commit -m 'airflow: training run {datetime.utcnow().strftime(\"%Y-%m-%d\")}' || true"
        ),
    )

    phase1 >> phase2 >> dvc_commit
