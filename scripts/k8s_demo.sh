#!/usr/bin/env bash
set -euo pipefail

NAMESPACE=salary
DEPLOYMENT=salary-api
SERVICE_URL="http://$(minikube ip):30080"
REQUESTS_PER_CHECK=${REQUESTS_PER_CHECK:-50}

section() {
  printf '\n========== %s ==========\n' "$1"
  date '+%Y-%m-%d %H:%M:%S'
}

serving_pod() {
  curl -s -m 5 "$SERVICE_URL/api/model" \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["served_by_pod"])'
}

count_requests_per_pod() {
  for _ in $(seq 1 "$REQUESTS_PER_CHECK"); do
    serving_pod
  done | sort | uniq -c
}

show_pods() {
  kubectl -n "$NAMESPACE" get pods -l app="$DEPLOYMENT" -o wide
}

section "1. Three replicas running at the same time"
kubectl -n "$NAMESPACE" get deployment "$DEPLOYMENT"
show_pods

section "2. Traffic distributed across replicas ($REQUESTS_PER_CHECK requests to the Service)"
echo "Service: $SERVICE_URL"
count_requests_per_pod

section "3. Self-healing: delete a pod while traffic keeps flowing"
victim=$(kubectl -n "$NAMESPACE" get pods -l app="$DEPLOYMENT" -o jsonpath='{.items[0].metadata.name}')
traffic_log=$(mktemp)
(
  for _ in $(seq 1 60); do
    curl -s -m 3 -o /dev/null -w '%{http_code}\n' "$SERVICE_URL/health" || echo "000"
    sleep 0.25
  done
) > "$traffic_log" &
traffic_pid=$!
sleep 1
echo "Deleting pod: $victim"
kubectl -n "$NAMESPACE" delete pod "$victim" --wait=false
kubectl -n "$NAMESPACE" rollout status deployment "$DEPLOYMENT" --timeout=180s
wait "$traffic_pid"
echo "Responses during deletion (HTTP code: count):"
sort "$traffic_log" | uniq -c
rm -f "$traffic_log"
show_pods

section "4. Scaling: 3 -> 5 replicas"
kubectl -n "$NAMESPACE" scale deployment "$DEPLOYMENT" --replicas=5
kubectl -n "$NAMESPACE" rollout status deployment "$DEPLOYMENT" --timeout=180s
show_pods
echo "Waiting ${ENDPOINT_PROPAGATION_SECONDS:-10}s for kube-proxy to route to the new endpoints..."
sleep "${ENDPOINT_PROPAGATION_SECONDS:-10}"
echo "Traffic with 5 replicas:"
count_requests_per_pod

section "4b. Scaling back: 5 -> 3 replicas"
kubectl -n "$NAMESPACE" scale deployment "$DEPLOYMENT" --replicas=3
kubectl -n "$NAMESPACE" wait --for=delete pod -l app="$DEPLOYMENT" --timeout=5s >/dev/null 2>&1 || true
sleep 5
show_pods
