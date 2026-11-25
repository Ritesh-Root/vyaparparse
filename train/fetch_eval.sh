#!/usr/bin/env bash
# Wait for an AutoScientist run, download + extract the best checkpoint, merge, and score on the test set.
# Usage: train/fetch_eval.sh <run_id> <name> [base_model]
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1; NAME=$2; BASE=${3:-Qwen/Qwen3.5-2B}
uv run --env-file .env python - "$RUN" "$NAME" <<'EOF'
import sys, time, tarfile, zstandard
from adaption import Adaption
rid, name = sys.argv[1], sys.argv[2]
c = Adaption()
while True:
    r = c.autoscientist.get(rid)
    if r.status in ("succeeded", "failed", "cancelled"):
        break
    time.sleep(60)
print("status", r.status, "iterations", r.iterations_completed, "best_win_rate", r.best_win_rate, "err", r.error)
print("best_hyperparams", r.best_hyperparams)
if r.status != "succeeded" or not r.download_available:
    sys.exit(1)
for attempt in range(6):
    try:
        with c.autoscientist.with_streaming_response.download(rid, timeout=1800) as resp:
            resp.stream_to_file(f"checkpoints/{name}.tgz")
        break
    except Exception as ex:
        print("download attempt", attempt + 1, "failed:", str(ex)[:120]); time.sleep(10)
else:
    sys.exit("download failed")
with open(f"checkpoints/{name}.tgz", "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as z, tarfile.open(fileobj=z, mode="r|") as t:
    t.extractall(f"checkpoints/{name}", filter="data")
e = c.datasets.invent(dataset_prompt="balance check", domains=["corporate_business"], rows=10, estimate=True)
print("available_credits", e.available_credits)
EOF
HF_HUB_OFFLINE=1 uv run python train/merge_lora.py "checkpoints/$NAME" "checkpoints/${NAME}_merged" --base "$BASE"
HF_HUB_OFFLINE=1 uv run python eval/run_model.py "checkpoints/${NAME}_merged" "$NAME" 2>&1 | grep -v '^\['
