"""Build the v3 training mix + a multilingual SILVER test set.

Inputs
  data/synth/judged_*.jsonl   translated rows that passed the number check, with a DeepSeek fidelity verdict
  data/synth/synth_505.jsonl, synth_606.jsonl  generator rows (labels correct by construction)
Rules
  - multilingual rows must have judge.faithful == True
  - SILVER test: 40 rows per language, held out BY SOURCE ORDER (gold JSON + its source message): every translation of a
    held-out source, in any language, is excluded from training -> no cross-language leakage
  - Hinglish rows never reuse a message used as a translation source for silver
Outputs
  data/splits/v3_train.jsonl, v3_val.jsonl (prompt = frozen build_prompt(message), completion = gold)
  eval/testset_silver.jsonl  (id, bucket=<lang>, text, gold)  -- machine-translated, verified, NOT hand-written
"""

import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vyapar.spec import build_prompt  # noqa: E402

N_HINGLISH, N_MULTI, SILVER_PER_LANG, N_VAL = 30000, 20000, 40, 500
rng = random.Random(303)


def lang_family(code):
    return code.split("-")[0]  # hi-Deva-IN -> hi ; or -> or


def main():
    judged = []
    for f in sorted(glob.glob(str(ROOT / "data/synth/judged_*.jsonl"))):
        judged += [json.loads(l) for l in open(f)]
    ok = [r for r in judged if r.get("judge", {}).get("faithful") is True]
    print("judged", len(judged), "faithful", len(ok), Counter(str(r.get("judge", {}).get("faithful")) for r in judged))
    by_lang = defaultdict(list)
    for r in ok:
        by_lang[lang_family(r["lang"])].append(r)

    # silver: pick held-out source orders (gold string) per language
    held_gold = set()
    silver = []
    for lang in sorted(by_lang):
        rs = by_lang[lang][:]
        rng.shuffle(rs)
        for r in rs:
            if sum(1 for s in silver if s["bucket"] == lang) >= SILVER_PER_LANG:
                break
            if r["completion"] in held_gold:
                continue
            held_gold.add(r["completion"])
            silver.append({"id": f"s{len(silver):04d}", "bucket": lang, "text": r["prompt"], "gold": json.loads(r["completion"])})

    # multilingual train pool: everything whose source order is not held out
    per_lang = N_MULTI // len(by_lang)
    multi = []
    for lang in sorted(by_lang):
        rs = [r for r in by_lang[lang] if r["completion"] not in held_gold]
        rng.shuffle(rs)
        multi += rs[:per_lang]

    # Hinglish generator rows, excluding any message whose gold order is held out
    hing = []
    for f in ["data/synth/synth_606.jsonl", "data/synth/synth_505.jsonl"]:
        for l in open(ROOT / f):
            r = json.loads(l)
            if json.dumps(json.loads(r["completion"]), ensure_ascii=False, separators=(",", ":")) in held_gold or r["completion"] in held_gold:
                continue
            hing.append(r)
    rng.shuffle(hing)
    hing = hing[:N_HINGLISH]

    rows = [{"message": r["prompt"], "completion": r["completion"], "lang": "hinglish-roman"} for r in hing] + \
           [{"message": r["prompt"], "completion": r["completion"], "lang": r["lang"]} for r in multi]
    rng.shuffle(rows)
    out = []
    for r in rows:
        g = json.loads(r["completion"])
        out.append({"prompt": build_prompt(r["message"]), "completion": json.dumps(g, ensure_ascii=False, separators=(",", ":")),
                    "message": r["message"], "lang": r["lang"]})
    val, train = out[:N_VAL], out[N_VAL:]
    for name, part in [("v3_train", train), ("v3_val", val)]:
        with open(ROOT / f"data/splits/{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(ROOT / "eval/testset_silver.jsonl", "w") as f:
        for s in silver:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("train", len(train), "val", len(val), "silver", len(silver), "languages", len(by_lang))
    print("train langs", Counter(lang_family(r["lang"]) for r in train).most_common())


if __name__ == "__main__":
    main()
