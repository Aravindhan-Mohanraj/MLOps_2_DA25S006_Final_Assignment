"""
FastAPI inference backend for Resume Fit Analyzer.

Endpoints:
  POST /predict       — resume + JD → verdict
  GET  /health        — liveness probe
  GET  /ready         — readiness probe (model loaded?)
  GET  /metrics       — Prometheus scrape endpoint
  GET  /pipeline-status — pipeline stage info for frontend viz
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from backend.app.schemas import PredictRequest, PredictResponse, HealthResponse, ReadyResponse
from backend.app import model as model_module
from backend.app.metrics import (
    REQUEST_COUNT,
    REQUEST_LATENCY,
    PREDICTION_LABEL,
    RESUME_CHAR_LENGTH,
    JD_CHAR_LENGTH,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_module.load_model()
    yield


app = FastAPI(
    title="Resume Fit Analyzer API",
    description="Classifies resume-job description pairs as Good Fit / Potential Fit / Not Fit",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if not model_module.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    RESUME_CHAR_LENGTH.observe(len(request.resume_text))
    JD_CHAR_LENGTH.observe(len(request.job_description))

    start = time.perf_counter()
    try:
        result = model_module.predict(request.resume_text, request.job_description)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    latency_s = time.perf_counter() - start

    verdict = result["verdict"]
    REQUEST_COUNT.labels(endpoint="/predict", verdict=verdict).inc()
    REQUEST_LATENCY.observe(latency_s)
    PREDICTION_LABEL.labels(label=verdict).inc()

    return PredictResponse(
        verdict=verdict,
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        model_version=model_module.get_model_version() or "unknown",
        inference_latency_ms=round(latency_s * 1000, 2),
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", model_loaded=model_module.is_loaded())


@app.get("/ready", response_model=ReadyResponse)
async def ready():
    loaded = model_module.is_loaded()
    if not loaded:
        raise HTTPException(status_code=503, detail="Model not ready")
    return ReadyResponse(ready=True, model_version=model_module.get_model_version())


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/pipeline-status")
async def pipeline_status():
    """Returns current pipeline stage metadata for frontend visualization."""
    import json
    from pathlib import Path

    stages = []
    for fname, stage_name in [
        ("data/raw/meta.json", "Data Ingestion"),
        ("data/processed/train.parquet", "Preprocessing"),
        ("models/best_phase1_run.txt", "Phase 1 Training"),
        ("models/production_model.txt", "Phase 2 Fine-tune & Registry"),
    ]:
        path = Path(fname)
        stages.append({
            "stage": stage_name,
            "completed": path.exists(),
            "file": fname,
        })

    prod_info = {}
    prod_path = Path("models/production_model.txt")
    if prod_path.exists():
        for line in prod_path.read_text().strip().splitlines():
            k, v = line.split("=", 1)
            prod_info[k.strip()] = v.strip()

    return {"stages": stages, "production_model": prod_info}
