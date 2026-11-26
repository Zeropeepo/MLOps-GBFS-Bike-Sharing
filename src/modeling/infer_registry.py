"""Load the Production model from MLflow Registry and predict one new row."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import pandas as pd

try:
    from src.modeling.train import NUMERIC_FEATURES, ROOT_DIR, TARGETS
except ModuleNotFoundError:
    from train import NUMERIC_FEATURES, ROOT_DIR, TARGETS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-uri",
        default="models:/GBFSBikeAvailabilityRegressor/Production",
        help="MLflow Registry URI; defaults to the Production stage.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT_DIR / "data/processed/station_features.csv",
    )
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)

    frame = pd.read_csv(args.data)
    features = frame[[*NUMERIC_FEATURES, "station_id"]].dropna(subset=["station_id"])
    if features.empty:
        raise SystemExit(f"Tidak ada baris fitur yang dapat diprediksi di {args.data}.")

    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce").astype("float64")
    features["station_id"] = features["station_id"].astype(str)

    model = mlflow.pyfunc.load_model(args.model_uri)
    sample = features.tail(1)
    prediction = model.predict(sample)
    result = pd.DataFrame(prediction, columns=TARGETS)

    print(f"model_uri={args.model_uri}")
    print("input:")
    print(sample.to_string(index=False))
    print("prediction:")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
