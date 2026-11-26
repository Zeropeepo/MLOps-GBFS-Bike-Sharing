"""Train and register one changed Random Forest configuration in MLflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

try:
    from src.modeling.train import (
        DATA_PATH,
        EXPERIMENT_NAME,
        REGISTERED_MODEL_NAME,
        ROOT_DIR,
        SKOPS_TRUSTED_TYPES,
        build_model,
        calculate_metrics,
        chronological_split,
        git_revision,
        load_data,
        sha256_file,
    )
except ModuleNotFoundError:
    from train import (
        DATA_PATH,
        EXPERIMENT_NAME,
        REGISTERED_MODEL_NAME,
        ROOT_DIR,
        SKOPS_TRUSTED_TYPES,
        build_model,
        calculate_metrics,
        chronological_split,
        git_revision,
        load_data,
        sha256_file,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--model-name", default=REGISTERED_MODEL_NAME)
    parser.add_argument("--n-estimators", type=int, default=250)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    args = parser.parse_args()

    data_path = args.data.resolve()
    X, y, timestamps = load_data(data_path)
    X_train, X_test, y_train, y_test, train_times, test_times = chronological_split(
        X, y, timestamps
    )
    parameters = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
    }

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    model = build_model(parameters)
    model.fit(X_train, y_train)
    predictions = pd.DataFrame(
        model.predict(X_test), columns=y_test.columns, index=X_test.index
    )
    metrics = calculate_metrics(y_test, predictions)
    signature = infer_signature(X_test, predictions)

    with mlflow.start_run(run_name="registry-candidate-250-trees") as run:
        mlflow.log_params(
            {
                **parameters,
                "random_state": 42,
                "split_strategy": "chronological_80_20_by_capture_time",
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "train_end_utc": train_times.max().isoformat(),
                "test_start_utc": test_times.min().isoformat(),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "git_revision": git_revision(),
                "feature_table_sha256": sha256_file(data_path),
                "processed_dvc_pointer_sha256": sha256_file(
                    ROOT_DIR / "data/processed.dvc"
                ),
                "selection_metric": "mean_rmse_minimize",
            }
        )
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="gbfs-bike-availability-regressor",
            signature=signature,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

    registered = mlflow.register_model(model_info.model_uri, args.model_name)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    description = (
        "LK-07 candidate trained with a changed Random Forest configuration; "
        f"mean_rmse={metrics['mean_rmse']:.6f}; run_id={run.info.run_id}."
    )
    client.update_model_version(
        name=args.model_name, version=registered.version, description=description
    )
    client.set_model_version_tag(
        args.model_name, registered.version, "selection_metric", "mean_rmse"
    )

    print(f"registered_model={args.model_name}")
    print(f"version={registered.version}")
    print(f"run_id={run.info.run_id}")
    print(f"parameters={parameters}")
    for name, value in sorted(metrics.items()):
        print(f"{name}={value:.6f}")


if __name__ == "__main__":
    main()
