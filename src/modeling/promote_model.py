"""Promote a selected MLflow model version and write its DVC metadata."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import yaml
from mlflow.tracking import MlflowClient

ROOT_DIR = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Registry version selected after comparison")
    parser.add_argument("--model-name", default="GBFSBikeAvailabilityRegressor")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    client = MlflowClient(tracking_uri=args.tracking_uri)
    version = client.get_model_version(args.model_name, args.version)
    if version.status != "READY":
        raise SystemExit(
            f"Model version {args.version} belum READY (status={version.status})."
        )

    run = client.get_run(version.run_id)
    metrics = run.data.metrics
    params = run.data.params
    if "mean_rmse" not in metrics:
        raise SystemExit("Run model tidak memiliki metrik mean_rmse untuk seleksi.")

    comparable_scores = []
    for candidate in client.search_model_versions(f"name='{args.model_name}'"):
        candidate_run = client.get_run(candidate.run_id)
        score = candidate_run.data.metrics.get("mean_rmse")
        if score is not None:
            comparable_scores.append((float(score), str(candidate.version)))
    if comparable_scores:
        best_score = min(score for score, _ in comparable_scores)
        if float(metrics["mean_rmse"]) > best_score + 1e-6:
            best_version = min(comparable_scores)[1]
            raise SystemExit(
                f"V{args.version} bukan kandidat terbaik (mean_rmse="
                f"{metrics['mean_rmse']:.6f}); V{best_version} memiliki "
                f"mean_rmse={best_score:.6f}. Evaluasi dan pilih versi terbaik."
            )

    client.update_model_version(
        args.model_name,
        args.version,
        description=(
            "LK-07 selected version. Evaluated on chronological holdout; "
            f"mean_rmse={metrics['mean_rmse']:.6f}; run_id={version.run_id}."
        ),
    )
    client.set_model_version_tag(args.model_name, args.version, "selected", "true")
    client.set_model_version_tag(
        args.model_name, args.version, "selection_metric", "mean_rmse"
    )

    client.transition_model_version_stage(
        args.model_name, args.version, "Staging", archive_existing_versions=True
    )
    client.transition_model_version_stage(
        args.model_name, args.version, "Production", archive_existing_versions=True
    )

    metadata = {
        "model_name": args.model_name,
        "model_version": str(args.version),
        "registry_uri": f"models:/{args.model_name}/Production",
        "stage": "Production",
        "run_id": version.run_id,
        "source_uri": version.source,
        "selection_metric": "mean_rmse",
        "metrics": {
            key: round(float(metrics[key]), 6)
            for key in sorted(metrics)
            if key.startswith(("mae_", "rmse_", "r2_")) or key == "mean_rmse"
        },
        "parameters": params,
        "data_lineage": {
            "feature_table": "data/processed/station_features.csv",
            "processed_dvc_pointer": "data/processed.dvc",
            "processed_dvc_pointer_sha256": sha256_file(
                ROOT_DIR / "data/processed.dvc"
            ),
            "raw_dvc_pointer_sha256": sha256_file(ROOT_DIR / "data/raw.dvc"),
            "feature_table_sha256": sha256_file(
                ROOT_DIR / "data/processed/station_features.csv"
            ),
        },
    }

    output = ROOT_DIR / "models/production_model.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    print(f"Promoted {args.model_name} version {args.version}: Staging -> Production")
    print(f"Metadata written: {output}")
    print(f"mean_rmse={metrics['mean_rmse']:.6f}")


if __name__ == "__main__":
    main()
