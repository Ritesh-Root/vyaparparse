#!/usr/bin/env bash
# Package eval assets + adapters as a private Kaggle dataset and run cloud/kaggle_eval.py on a Kaggle GPU.
# Usage: cloud/push_eval.sh '<jobs json>' <adapter_name>...
#   e.g. cloud/push_eval.sh '[{"name":"v1_2b","base":"Qwen/Qwen3.5-2B","adapter":"adapters/v1_2b"}]' v1_2b
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=$1; shift
USER=$(uv run --env-file .env kaggle config view 2>/dev/null | awk '/username/{print $3}')
B=build/kaggle_ds; K=build/kaggle_kernel
rm -rf "$B" "$K"; mkdir -p "$B/vyapar" "$B/eval" "$B/adapters" "$K"
cp vyapar/*.py "$B/vyapar/"; cp eval/score.py eval/testset.jsonl eval/testset_v2.jsonl "$B/eval/"; [ -f eval/testset_silver.jsonl ] && cp eval/testset_silver.jsonl "$B/eval/"
for a in "$@"; do mkdir -p "$B/adapters/$a"; cp "checkpoints/$a/adapter_config.json" "checkpoints/$a/adapter_model.safetensors" "$B/adapters/$a/"; done
echo "$JOBS" > "$B/jobs.json"
cat > "$B/dataset-metadata.json" <<EOF
{"title": "vyaparparse-eval", "id": "$USER/vyaparparse-eval", "licenses": [{"name": "CC0-1.0"}]}
EOF
if uv run --env-file .env kaggle datasets status "$USER/vyaparparse-eval" >/dev/null 2>&1; then
  uv run --env-file .env kaggle datasets version -p "$B" -m "update $(date +%s)" -r zip -q
else
  uv run --env-file .env kaggle datasets create -p "$B" -r zip -q
fi
# wait until the new dataset version is ready AND serves this push's jobs.json (Kaggle versions propagate slowly)
for i in $(seq 1 90); do
  rm -rf /tmp/_vp_jobs; mkdir -p /tmp/_vp_jobs
  uv run --env-file .env kaggle datasets download "$USER/vyaparparse-eval" -f jobs.json -p /tmp/_vp_jobs -q --force >/dev/null 2>&1 || true
  (cd /tmp/_vp_jobs && unzip -o -q jobs.json.zip 2>/dev/null || true)
  if [ -f /tmp/_vp_jobs/jobs.json ] && [ "$(cat /tmp/_vp_jobs/jobs.json)" = "$JOBS" ]; then echo "dataset version live"; break; fi
  sleep 20
done
cp cloud/kaggle_eval.py "$K/"
cat > "$K/kernel-metadata.json" <<EOF
{"id": "$USER/vyaparparse-eval-run", "title": "vyaparparse-eval-run", "code_file": "kaggle_eval.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$USER/vyaparparse-eval"], "competition_sources": [], "kernel_sources": []}
EOF
uv run --env-file .env kaggle kernels push -p "$K"
echo "pushed $USER/vyaparparse-eval-run"
