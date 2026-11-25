#!/usr/bin/env bash
# Wait for the Kaggle eval kernel to finish and pull its outputs into eval/runs/cloud/.
set -euo pipefail
cd "$(dirname "$0")/.."
USER=$(uv run --env-file .env kaggle config view 2>/dev/null | awk '/username/{print $3}')
K="$USER/vyaparparse-eval-run"
while true; do
  s=$(uv run --env-file .env kaggle kernels status "$K" 2>&1 | tail -1 || true)
  echo "$(date +%H:%M) $s"
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 60
done
mkdir -p eval/runs/cloud
uv run --env-file .env kaggle kernels output "$K" -p eval/runs/cloud -o -q || true
cat eval/runs/cloud/runs/summary.json 2>/dev/null || tail -40 eval/runs/cloud/*.log
