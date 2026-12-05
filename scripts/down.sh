#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

MLFLOW_PID_FILE="mlflow-data/mlflow.pid"

if command -v kubectl >/dev/null 2>&1 && minikube status >/dev/null 2>&1; then
  kubectl delete namespace salary --ignore-not-found --wait=true
fi

if [[ -f "$MLFLOW_PID_FILE" ]]; then
  pid="$(cat "$MLFLOW_PID_FILE")"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid"
    echo "MLflow detenido (pid $pid)."
  fi
  rm -f "$MLFLOW_PID_FILE"
else
  echo "MLflow no fue levantado por make up; se deja como está."
fi

echo "El clúster sigue encendido; para apagarlo: minikube stop"
