#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

MLFLOW_PORT="${MLFLOW_PORT:-5000}"
MLFLOW_URL="http://localhost:$MLFLOW_PORT"
MLFLOW_PID_FILE="mlflow-data/mlflow.pid"
MLFLOW_LOG_FILE="mlflow-data/mlflow.log"
PYTHON=".venv/bin/python"
IMAGE="${IMAGE:-salary-api:0.2.0}"

step() {
  printf '\n\033[1;32m==> %s\033[0m\n' "$1"
}

fail() {
  printf '\n\033[1;31mERROR:\033[0m %s\n' "$1" >&2
  exit 1
}

require_tools() {
  local missing=()
  for tool in uv docker minikube kubectl curl; do
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
  done
  if ((${#missing[@]})); then
    fail "faltan herramientas: ${missing[*]}. Ver la sección Requisitos del README."
  fi
  docker info >/dev/null 2>&1 || fail "Docker no está corriendo o el usuario no tiene permisos sobre él."
}

install_dependencies() {
  if [[ -x "$PYTHON" ]]; then
    echo "Entorno virtual ya instalado."
  else
    make install
  fi
}

mlflow_is_up() {
  curl -sf "$MLFLOW_URL/health" >/dev/null 2>&1
}

start_mlflow() {
  if mlflow_is_up; then
    echo "MLflow ya responde en $MLFLOW_URL."
    return
  fi
  mkdir -p mlflow-data
  nohup ./scripts/start_mlflow.sh >"$MLFLOW_LOG_FILE" 2>&1 &
  echo $! >"$MLFLOW_PID_FILE"
  for _ in $(seq 1 60); do
    mlflow_is_up && { echo "MLflow listo en $MLFLOW_URL (log: $MLFLOW_LOG_FILE)."; return; }
    sleep 1
  done
  fail "MLflow no respondió en 60 s. Revisar $MLFLOW_LOG_FILE."
}

champion_is_registered() {
  MLFLOW_TRACKING_URI="$MLFLOW_URL" MLFLOW_DISABLE_AGENT_HINT=1 "$PYTHON" -c "
from mlflow import MlflowClient
MlflowClient().get_model_version_by_alias('salary-classifier', 'champion')
" >/dev/null 2>&1
}

train_and_register() {
  if champion_is_registered; then
    echo "El modelo salary-classifier@champion ya está registrado."
    return
  fi
  make train
  make register
}

start_cluster() {
  if minikube status >/dev/null 2>&1; then
    echo "minikube ya está corriendo."
  else
    minikube start
  fi
}

deploy() {
  make docker-build IMAGE="$IMAGE"
  if ! make k8s-deploy IMAGE="$IMAGE"; then
    fail "los pods no quedaron listos. Si el host usa ufw, los pods no llegan a MLflow:
  sudo ufw allow from <subred-de-minikube> to any port $MLFLOW_PORT proto tcp
  (la subred sale de: docker network inspect minikube)"
  fi
}

main() {
  step "1/5 Verificando herramientas"
  require_tools
  step "2/5 Instalando dependencias de Python"
  install_dependencies
  step "3/5 Levantando MLflow"
  start_mlflow
  step "4/5 Entrenando y registrando el modelo"
  train_and_register
  step "5/5 Desplegando en Kubernetes"
  start_cluster
  deploy

  local web_url
  web_url="$(minikube service -n salary salary-api --url)"
  step "Listo"
  echo "Web y API:  $web_url"
  echo "Swagger:    $web_url/docs"
  echo "MLflow UI:  $MLFLOW_URL"
  echo "Para apagar todo: make down"
}

main "$@"
