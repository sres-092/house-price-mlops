"""
app.py — the FastAPI serving layer (the ONLINE half of the pipeline).

Loads the model once at startup via the lifespan handler, then exposes:
  GET  /             - basic info
  GET  /health       - readiness check (used by Docker/k8s)
  GET  /model/info   - model metadata + metrics
  POST /predict      - one prediction
  POST /predict/batch- many predictions

Note on async: model inference is CPU-bound and synchronous. Calling it
directly inside an `async def` would block the event loop, so we hand it to a
threadpool with `run_in_threadpool`. That keeps the server responsive — a
small but real piece of correct async design.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from starlette.concurrency import run_in_threadpool

from src.model import ModelService, ModelNotLoadedError
from src.schemas import (
    HouseFeatures, PredictionResponse, BatchRequest, BatchResponse,
)

service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the app starts (not per request).
    try:
        service.load()
        print("Model loaded.")
    except ModelNotLoadedError as e:
        # Start anyway so /health can report the problem instead of crashing.
        print(f"WARNING: {e}")
    yield


app = FastAPI(
    title="House Price Predictor API",
    description="Serves a trained scikit-learn regression model. An MLOps demo.",
    version="1.0.0",
    lifespan=lifespan,
)


def _to_response(value: float) -> PredictionResponse:
    # Derive both fields from the SAME rounded value so they stay consistent.
    rounded = round(value, 4)
    return PredictionResponse(
        predicted_value=rounded,
        predicted_price_usd=round(rounded * 100_000, 2),
        version=service.version,
    )


@app.get("/")
async def root():
    return {
        "service": "house-price-predictor",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok" if service.is_loaded else "model_not_loaded",
        "model_loaded": service.is_loaded,
    }


@app.get("/model/info")
async def model_info():
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return service.metadata


@app.post("/predict", response_model=PredictionResponse)
async def predict(features: HouseFeatures):
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Train first.")
    value = await run_in_threadpool(service.predict, features.model_dump())
    return _to_response(value)


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(req: BatchRequest):
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    values = await run_in_threadpool(
        lambda: [service.predict(i.model_dump()) for i in req.items]
    )
    return BatchResponse(predictions=[_to_response(v) for v in values])
