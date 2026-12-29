import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from lab10.app.config import CLASS_NAMES, DEFAULT_LOG_PATH, MODEL_PATH
from lab10.app.inference import ModelService
from lab10.app.logger_utils import RequestLogger
from lab10.app.preprocessing import input_sha256, validate_normalized_image
from lab10.app.schemas import HealthResponse, PredictRequest, PredictResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    log_path = Path(os.getenv("REQUEST_LOG_PATH", str(DEFAULT_LOG_PATH)))
    app.state.model = ModelService(MODEL_PATH)
    app.state.logger = RequestLogger(log_path)
    try:
        yield
    finally:
        app.state.logger.close()


app = FastAPI(
    title="Fashion-MNIST FlexCNN Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={"detail": f"Invalid request payload: {exc.errors()[0].get('msg', 'validation failed')}"},
    )


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    model: ModelService | None = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=model.model_path.name,
        model_version=model.model_version,
        providers=model.providers,
        ort_threads=model.threads,
        input_shape=[1, 1, 28, 28],
        load_time_ms=round(model.load_time_ms, 3),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    t0 = time.perf_counter()
    try:
        tensor = validate_normalized_image(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    model: ModelService | None = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    probs = model.predict_probs(tensor)[0]
    pred_idx = int(probs.argmax())
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    latency_ms = (time.perf_counter() - t0) * 1e3

    req_hash = input_sha256(tensor)
    request.app.state.logger.log(
        input_hash=req_hash,
        prediction=pred_idx,
        predicted_label=pred_label,
        confidence=confidence,
        latency_ms=latency_ms,
        tensor=tensor,
    )

    return PredictResponse(
        probabilities=[round(float(p), 6) for p in probs],
        predicted_class=pred_idx,
        predicted_label=pred_label,
        confidence=round(confidence, 6),
        latency_ms=round(latency_ms, 4),
        model_version=model.model_version,
    )
