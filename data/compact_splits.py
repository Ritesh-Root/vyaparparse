"""Write compact copies of the prompt-expanded training splits (the full prompt is rebuilt by vyapar.spec.build_prompt).
data/splits/<name>.jsonl -> data/splits/compact/<name>.jsonl with {"message", "completion", "lang"?}.
Usage: uv run python data/compact_splits.py
"""
import glob, json, os
os.makedirs("data/splits/compact", exist_ok=True)
for f in sorted(glob.glob("data/splits/*_train.jsonl") + glob.glob("data/splits/*_val.jsonl")):
    out = os.path.join("data/splits/compact", os.path.basename(f))
    n = 0
    with open(out, "w") as fo:
        for line in open(f):
            r = json.loads(line)
            msg = r.get("message") or r["prompt"].split("CUSTOMER MESSAGE:\n", 1)[-1]
            row = {"message": msg, "completion": r["completion"]}
            if r.get("lang"):
                row["lang"] = r["lang"]
            fo.write(json.dumps(row, ensure_ascii=False) + "\n"); n += 1
    print(f"{out}: {n} rows, {os.path.getsize(out)/1e6:.1f} MB")
