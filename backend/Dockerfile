FROM python:3.11-slim

WORKDIR /app

# System deps for tokenizers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git && \
    rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt

RUN pip install --upgrade pip && \
    pip install torch==2.2.2+cu121 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements.txt

# Copy source
COPY src/ ./src/
COPY backend/ ./backend/
COPY params.yaml ./params.yaml
COPY setup.py ./setup.py
RUN pip install -e .

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
