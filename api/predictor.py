"""Model predictor and loader component connecting to MLflow Tracking Server."""

from __future__ import annotations

import logging
import os
from typing import Any, List, Optional

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from api.schemas import PredictionItem, StationFeatureInput
from src.modeling.train import CATEGORICAL_FEATURES, NUMERIC_FEATURES

LOGGER = logging.getLogger("gbfs_api_predictor")
ALL_FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]


class GBFSPredictor:
    """Load the registered GBFS model from MLflow and serve forecasts."""

    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        model_uri: Optional[str] = None,
        model_name: str = "GBFSBikeAvailabilityRegressor",
    ) -> None:
        self.tracking_uri = tracking_uri or os.getenv(
            "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"
        )
        self.model_uri = model_uri or os.getenv(
            "MODEL_URI", "models:/GBFSBikeAvailabilityRegressor/Production"
        )
        self.model_name = model_name
        self.model: Any = None
        self.model_version: Optional[str] = None
        self.run_id: Optional[str] = None
        self.flavor: Optional[str] = None

    def load_model(self) -> None:
        """Load the model artifact from MLflow and record registry metadata."""
        LOGGER.info(
            "Loading model from %s with tracking URI %s",
            self.model_uri,
            self.tracking_uri,
        )
        active_uri = self.tracking_uri
        mlflow.set_tracking_uri(active_uri)

        try:
            self.model = mlflow.pyfunc.load_model(self.model_uri)
        except Exception as exc:
            allow_fallback = os.getenv("ALLOW_SQLITE_FALLBACK", "0") == "1"
            fallback_uri = os.getenv("FALLBACK_SQLITE_URI", "sqlite:///mlflow.db")

            if not allow_fallback or active_uri == fallback_uri or not os.path.exists("mlflow.db"):
                LOGGER.error("Failed to load model from %s: %s", self.model_uri, exc)
                raise

            LOGGER.warning("Tracking URI %s unreachable; falling back to %s", active_uri, fallback_uri)
            active_uri = fallback_uri
            mlflow.set_tracking_uri(active_uri)
            self.model = mlflow.pyfunc.load_model(self.model_uri)

        LOGGER.info("Model loaded successfully from %s", self.model_uri)
        self._populate_metadata(active_uri)

    def _populate_metadata(self, active_uri: str) -> None:
        if hasattr(self.model, "metadata"):
            self.run_id = getattr(self.model.metadata, "run_id", None)
            flavors = getattr(self.model.metadata, "flavors", {})
            self.flavor = list(flavors.keys())[0] if flavors else "sklearn"

        try:
            client = MlflowClient(tracking_uri=active_uri)
            versions = client.search_model_versions(f"name='{self.model_name}'")
            for version in versions:
                if version.run_id == self.run_id:
                    self.model_version = str(version.version)
                    break
        except Exception as exc:
            LOGGER.warning("Could not resolve model version from registry: %s", exc)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, stations: List[StationFeatureInput]) -> List[PredictionItem]:
        """Run inference for one or more station feature records."""
        if not self.is_loaded:
            raise RuntimeError("Model belum dimuat. Panggil load_model() terlebih dahulu.")

        frame = pd.DataFrame([station.model_dump() for station in stations])

        for col in NUMERIC_FEATURES:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")
        frame["station_id"] = frame["station_id"].astype(str)

        raw_preds = self.model.predict(frame[ALL_FEATURE_COLUMNS])
        preds_arr = np.asarray(raw_preds)

        return [
            PredictionItem(
                station_id=station.station_id,
                predicted_num_bikes_30m=round(float(preds_arr[idx][0]), 2),
                predicted_num_docks_30m=round(float(preds_arr[idx][1]), 2),
            )
            for idx, station in enumerate(stations)
        ]
