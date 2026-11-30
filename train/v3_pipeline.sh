#!/usr/bin/env bash
# Unattended v3 chain: wait for judges -> merge -> build v3 + silver -> 2nd-pass judge on silver -> upload -> AutoScientist 2B+4B
# -> fetch adapters -> Kaggle eval of all models on TS1/TS2/silver. Heavy compute runs on Adaption + Kaggle, never locally.
set -euo pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date +%H:%M)] $*"; }

log "waiting for judge processes"
while pgrep -f "judge_batch.py data/synth/judge_in_v3" >/dev/null; do sleep 60; done

log "merging judge outputs"
uv run python - <<'EOF'
import json
seen, out = set(), []
for f in ["data/synth/judgedA_v3.jsonl", "data/synth/judgedD_v3.jsonl"]:
    for r in map(json.loads, open(f)):
        k = (r["prompt"], r["completion"])
        if k in seen:
            continue
        seen.add(k); r["judge"]["judge_model"] = "glm-5.3-flash(brief)" if "judgedA" in f else "deepseek-v4-flash"; out.append(r)
with open("data/synth/judged_v3.jsonl", "w") as fh:
    for r in out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print("merged", len(out), Counter(str(r["judge"]["faithful"]) for r in out))
EOF

log "building v3"
uv run python data/build_v3.py

log "second independent judge pass on the silver test set (other model than the first pass)"
uv run python - <<'EOF'
import json
judged = {(r["prompt"], json.dumps(json.loads(r["completion"]), ensure_ascii=False, separators=(",", ":"))): r["judge"].get("judge_model", "")
          for r in map(json.loads, open("data/synth/judged_v3.jsonl"))}
rows = [json.loads(l) for l in open("eval/testset_silver.jsonl")]
for model in ["glm-5.3-flash", "deepseek-v4-flash"]:
    part = []
    for s in rows:
        first = judged.get((s["text"], json.dumps(s["gold"], ensure_ascii=False, separators=(",", ":"))), "")
        other = "deepseek-v4-flash" if first.startswith("glm") else "glm-5.3-flash"
        if other == model:
            part.append({"prompt": s["text"], "completion": json.dumps(s["gold"], ensure_ascii=False), "id": s["id"]})
    open(f"data/synth/silver_2nd_{model}.jsonl", "w").writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in part)
    print(model, len(part))
EOF
uv run --env-file .env python data/judge_batch.py data/synth/silver_2nd_glm-5.3-flash.jsonl data/synth/silver_2nd_glm.judged.jsonl --model glm-5.3-flash --workers 6 --brief
uv run --env-file .env python data/judge_batch.py data/synth/silver_2nd_deepseek-v4-flash.jsonl data/synth/silver_2nd_ds.judged.jsonl --model deepseek-v4-flash --workers 6
uv run python - <<'EOF'
import json
bad = set()
for f in ["data/synth/silver_2nd_glm.judged.jsonl", "data/synth/silver_2nd_ds.judged.jsonl"]:
    for r in map(json.loads, open(f)):
        if r["judge"]["faithful"] is not True:
            bad.add(r["id"])
rows = [json.loads(l) for l in open("eval/testset_silver.jsonl")]
keep = [r for r in rows if r["id"] not in bad]
open("eval/testset_silver.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
from collections import Counter
print("silver kept", len(keep), "of", len(rows), "| per language", dict(sorted(Counter(r["bucket"] for r in keep).items())))
EOF

log "uploading v3 (two copies: Adaption allows one training run per dataset)"
cp data/splits/v3_train.jsonl data/splits/v3_train_4b.jsonl
D2=$(uv run --env-file .env python data/upload_raw.py data/splits/v3_train.jsonl | awk '/dataset_id/{print $2}')
D4=$(uv run --env-file .env python data/upload_raw.py data/splits/v3_train_4b.jsonl | awk '/dataset_id/{print $2}')
log "datasets $D2 $D4"

log "launching AutoScientist v3 runs"
RUNS=$(uv run --env-file .env python - "$D2" "$D4" <<'EOF'
import sys
from adaption import Adaption
c = Adaption()
hp = {"training_type": "lora", "lora_r": 32, "lora_alpha": 64, "learning_rate": 1e-4, "n_epochs": 2, "train_on_inputs": False}
ids = []
for ds, model in [(sys.argv[1], "Qwen/Qwen3.5-2B"), (sys.argv[2], "Qwen/Qwen3.5-4B")]:
    r = c.autoscientist.create(dataset_id=ds, model=model, max_iterations=3, target_win_rate=0.95, augmentation_domain_rows=0,
                               augmentation_general_rows=0, training_method="instruction", data_format="chat",
                               column_mapping={"prompt": "original_prompt", "completion": "original_completion"}, hyperparams=hp,
                               idempotency_key=f"vyaparparse-v3-{model.split('-')[-1].lower()}-{ds[:8]}")
    ids.append(r.id)
print(f"{ids[0]}:v3_2b {ids[1]}:v3_4b")
EOF
)
log "runs $RUNS"
echo "$RUNS" > train/v3_runs.txt

log "waiting for training + fetching adapters"
uv run --env-file .env python train/fetch_adapter.py $RUNS

log "Kaggle eval: all models on TS1 / TS2 / silver"
mkdir -p checkpoints
cloud/push_eval.sh '[{"name":"v3_2b","base":"Qwen/Qwen3.5-2B","adapter":"adapters/v3_2b","bs":8},{"name":"v3_4b","base":"Qwen/Qwen3.5-4B","adapter":"adapters/v3_4b","bs":4},{"name":"v2_2b","base":"Qwen/Qwen3.5-2B","adapter":"adapters/v2_2b","bs":8},{"name":"v2_4b","base":"Qwen/Qwen3.5-4B","adapter":"adapters/v2_4b","bs":4},{"name":"base_2b","base":"Qwen/Qwen3.5-2B","adapter":null,"bs":8},{"name":"base_4b","base":"Qwen/Qwen3.5-4B","adapter":null,"bs":4}]' v3_2b v3_4b v2_2b v2_4b
sleep 60
mv eval/runs/cloud/runs "eval/runs/cloud/runs_before_v3_$(date +%s)" 2>/dev/null || true
cloud/pull_eval.sh
mkdir -p eval/runs/cloud_v3 && cp eval/runs/cloud/runs/* eval/runs/cloud_v3/
log "DONE"
