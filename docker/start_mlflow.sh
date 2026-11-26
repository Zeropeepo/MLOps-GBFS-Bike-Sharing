#!/usr/bin/env bash
set -e

mkdir -p /mlflow/artifacts

# Seed the persistent volume once and rewrite host-specific mlruns paths to HTTP artifact URIs.
if [ ! -f /mlflow/mlflow.db ] && [ -f /app/mlflow.db ]; then
    cp /app/mlflow.db /mlflow/mlflow.db

    python - <<'PY'
import sqlite3

con = sqlite3.connect("/mlflow/mlflow.db")
for table, col in [
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "storage_location"),
]:
    rows = con.execute(f"SELECT DISTINCT {col} FROM {table} WHERE {col} LIKE '%/mlruns%'").fetchall()
    for (val,) in rows:
        prefix = val.split("/mlruns", 1)[0] + "/mlruns"
        con.execute(
            f"UPDATE {table} SET {col} = replace({col}, ?, 'mlflow-artifacts:') WHERE {col} LIKE ?",
            (prefix, f"{prefix}%"),
        )
con.commit()
con.close()
PY
fi

if [ -d /app/mlruns ]; then
    cp -rn /app/mlruns/* /mlflow/artifacts/ 2>/dev/null || true
fi

exec mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri sqlite:////mlflow/mlflow.db \
    --artifacts-destination /mlflow/artifacts \
    --serve-artifacts \
    --allowed-hosts "*"
