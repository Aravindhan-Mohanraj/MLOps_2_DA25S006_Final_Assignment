#!/usr/bin/env bash
# Run once: creates venv + installs all GPU deps
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== Creating virtualenv ==="
python3 -m venv venv

source venv/bin/activate

echo "=== Upgrading pip ==="
pip install --upgrade pip wheel setuptools

echo "=== Installing PyTorch with CUDA 12.1 ==="
pip install torch==2.2.2+cu121 torchvision==0.17.2+cu121 torchaudio==2.2.2+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

echo "=== Installing remaining requirements ==="
# Install everything except torch lines (already installed)
grep -v "^torch\|^torchvision\|^torchaudio\|^#\|^$" requirements-dev.txt | pip install -r /dev/stdin

echo "=== Installing project in editable mode ==="
pip install -e .

echo "=== Installing Airflow ==="
AIRFLOW_VERSION=2.9.1
PYTHON_VERSION="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"
pip install "apache-airflow==${AIRFLOW_VERSION}" --constraint "${CONSTRAINT_URL}"

echo "=== Verifying GPU ==="
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo ""
echo "=== Setup complete. Activate with: source venv/bin/activate ==="
