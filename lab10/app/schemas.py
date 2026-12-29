from typing import Any
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    # Validated explicitly in preprocessing.py so every shape/type/range error returns a clear HTTP 400
    image: Any = Field(..., description="28x28 grayscale float32 image normalized with mean=0.2860, std=0.3530")


class PredictResponse(BaseModel):
    probabilities: list[float] = Field(..., min_length=10, max_length=10)
    predicted_class: int = Field(..., ge=0, le=9)
    predicted_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    latency_ms: float = Field(..., ge=0.0)
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    providers: list[str]
    ort_threads: int
    input_shape: list[int]
    load_time_ms: float
