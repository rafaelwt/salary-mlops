#!/usr/bin/env bash
set -euo pipefail

BASE_URL="https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive"
RAW_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"

mkdir -p "$RAW_DIR"
for year in 2024 2025; do
  curl -sSfL -o "$RAW_DIR/so-$year.csv" "$BASE_URL/$year/results.csv"
  echo "downloaded $RAW_DIR/so-$year.csv"
done
