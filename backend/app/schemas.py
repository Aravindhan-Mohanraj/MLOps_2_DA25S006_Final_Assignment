"""Pydantic request/response schemas for the Resume Fit API."""

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    resume_text: str = Field(..., min_length=10, description="Plain-text resume content")
    job_description: str = Field(..., min_length=10, description="Plain-text job description")


class PredictResponse(BaseModel):
    verdict: str = Field(..., description="Good Fit | Potential Fit | Not Fit")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probability of predicted class")
    probabilities: dict[str, float] = Field(..., description="Class probabilities for all 3 labels")
    model_version: str = Field(..., description="MLflow model version used for this prediction")
    inference_latency_ms: float = Field(..., description="End-to-end inference time in milliseconds")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ReadyResponse(BaseModel):
    ready: bool
    model_version: str | None = None
