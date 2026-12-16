#!/usr/bin/env bash
# v3.1: v3 split rebuilt with the hold-out fix (generic not_an_order/cancel golds are no longer held out),
# reusing the 2nd-pass-verified silver set. Upload -> AutoScientist 2B+4B -> fetch adapters -> Kaggle eval.
set -euo pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date +%H:%M)] $*"; }

log "uploading v3.1 (two copies: one training run per dataset)"
cp data/splits/v3_train.jsonl data/splits/v31_train_4b.jsonl
D2=$(uv run --env-file .env python data/upload_raw.py data/splits/v3_train.jsonl | awk '/dataset_id/{print $2}')
D4=$(uv run --env-file .env python data/upload_raw.py data/splits/v31_train_4b.jsonl | awk '/dataset_id/{print $2}')
log "datasets $D2 $D4"

RUNS=$(uv run --env-file .env python - "$D2" "$D4" <<'PY'
import sys
from adaption import Adaption
c = Adaption()
hp = {"training_type": "lora", "lora_r": 32, "lora_alpha": 64, "learning_rate": 1e-4, "n_epochs": 2, "train_on_inputs": False}
ids = []
for ds, model in [(sys.argv[1], "Qwen/Qwen3.5-2B"), (sys.argv[2], "Qwen/Qwen3.5-4B")]:
    r = c.autoscientist.create(dataset_id=ds, model=model, max_iterations=3, target_win_rate=0.95, augmentation_domain_rows=0,
                               augmentation_general_rows=0, training_method="instruction", data_format="chat",
                               column_mapping={"prompt": "original_prompt", "completion": "original_completion"}, hyperparams=hp,
                               idempotency_key=f"vyaparparse-v31-{model.split('-')[-1].lower()}-{ds[:8]}")
    ids.append(r.id)
print(f"{ids[0]}:v31_2b {ids[1]}:v31_4b")
PY
)
log "runs $RUNS"
echo "$RUNS" > train/v31_runs.txt

log "waiting for training + fetching adapters"
uv run --env-file .env python train/fetch_adapter.py $RUNS

log "Kaggle eval"
cloud/push_eval.sh '[{"name":"v31_2b","base":"Qwen/Qwen3.5-2B","adapter":"adapters/v31_2b","bs":8},{"name":"v31_4b","base":"Qwen/Qwen3.5-4B","adapter":"adapters/v31_4b","bs":4},{"name":"v2_4b","base":"Qwen/Qwen3.5-4B","adapter":"adapters/v2_4b","bs":4,"sets":["t3"]},{"name":"base_2b","base":"Qwen/Qwen3.5-2B","adapter":null,"bs":8,"sets":["t3"]},{"name":"base_4b","base":"Qwen/Qwen3.5-4B","adapter":null,"bs":4,"sets":["t3"]}]' v31_2b v31_4b v2_4b
sleep 60
mv eval/runs/cloud/runs "eval/runs/cloud/runs_before_v31_$(date +%s)" 2>/dev/null || true
cloud/pull_eval.sh
mkdir -p eval/runs/cloud_v31 && cp eval/runs/cloud/runs/* eval/runs/cloud_v31/
log "DONE"
