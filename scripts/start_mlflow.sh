#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$PROJECT_DIR/mlflow-data"
mkdir -p "$DATA_DIR/artifacts"

exec "$PROJECT_DIR/.venv/bin/mlflow" server \
  --host 0.0.0.0 \
  --port "${MLFLOW_PORT:-5000}" \
  --backend-store-uri "sqlite:///$DATA_DIR/mlflow.db" \
  --artifacts-destination "$DATA_DIR/artifacts" \
  --serve-artifacts \
  --allowed-hosts "localhost,localhost:*,127.0.0.1,127.0.0.1:*,host.minikube.internal,host.minikube.internal:*,host.docker.internal,host.docker.internal:*,192.168.*,10.*,172.*"
