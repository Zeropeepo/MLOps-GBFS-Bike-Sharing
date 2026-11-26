"""FastAPI inference service for GBFS Bike-Sharing Forecasting."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import List, Union

from fastapi import FastAPI, HTTPException, status

from api.predictor import ALL_FEATURE_COLUMNS, GBFSPredictor
from src.modeling.train import TARGETS
from api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    StationFeatureInput,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("gbfs_api")

predictor = GBFSPredictor()


def _ensure_model_loaded() -> None:
    if predictor.is_loaded:
        return

    try:
        predictor.load_model()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Gagal memuat model dari MLflow tracking server: {exc}",
        ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the production model on startup without blocking health probes."""
    LOGGER.info("Starting GBFS Bike-Sharing Inference Service...")

    try:
        predictor.load_model()
    except Exception as exc:
        LOGGER.warning("Model unavailable at startup (%s); will retry on request.", exc)

    yield
    LOGGER.info("Shutting down GBFS Bike-Sharing Inference Service...")


app = FastAPI(
    title="GBFS Bike-Sharing Forecast API",
    description=(
        "REST API inferensi prediksi ketersediaan sepeda dan dok kosong 30 menit "
        "ke depan dari MLflow Model Registry."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    return {
        "service": "GBFS Bike-Sharing Forecast API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "model_info_url": "/model-info",
        "predict_url": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health() -> HealthResponse:
    if not predictor.is_loaded:
        try:
            predictor.load_model()
        except Exception:
            pass

    return HealthResponse(
        status="healthy" if predictor.is_loaded else "degraded",
        service="gbfs-api-service",
        model_loaded=predictor.is_loaded,
        mlflow_tracking_uri=predictor.tracking_uri,
        model_uri=predictor.model_uri,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model Registry"])
def model_info() -> ModelInfoResponse:
    _ensure_model_loaded()

    return ModelInfoResponse(
        status="active",
        model_name=predictor.model_name,
        model_uri=predictor.model_uri,
        model_version=predictor.model_version,
        run_id=predictor.run_id,
        flavor=predictor.flavor,
        features=ALL_FEATURE_COLUMNS,
        targets=TARGETS,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(
    payload: Union[PredictRequest, StationFeatureInput, List[StationFeatureInput]],
) -> PredictResponse:
    """Predict bike and dock availability 30 minutes ahead for one or more stations."""
    _ensure_model_loaded()

    if isinstance(payload, PredictRequest):
        stations_list = payload.stations
    elif isinstance(payload, list):
        stations_list = payload
    else:
        stations_list = [payload]

    if not stations_list:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Payload stations tidak boleh kosong.",
        )

    try:
        results = predictor.predict(stations_list)
    except Exception as exc:
        LOGGER.exception("Error executing prediction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Gagal melakukan inferensi: {exc}",
        ) from exc

    return PredictResponse(
        model_uri=predictor.model_uri,
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        predictions=results,
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, reload=False)
