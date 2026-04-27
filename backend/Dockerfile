FROM python:3.11-slim

WORKDIR /app

# System deps for tokenizers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git && \
    rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./requirements.txt

RUN pip install --upgrade pip && \
    pip install torch==2.2.2+cpu --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

# Copy source
COPY src/ ./src/
COPY backend/ ./backend/
COPY params.yaml ./params.yaml
COPY setup.py ./setup.py
RUN pip install -e .

# Pre-download tokenizer so the container runs without internet
RUN python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
