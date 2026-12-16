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
import os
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


# Unicode blocks of each language's expected script(s). A translated row must actually be written in that script
# (failed translations sometimes come back as untouched Romanised Hinglish with a non-Latin language tag).
SCRIPT_RANGES = {
    "deva": [(0x0900, 0x097F)], "beng": [(0x0980, 0x09FF)], "guru": [(0x0A00, 0x0A7F)], "gujr": [(0x0A80, 0x0AFF)],
    "orya": [(0x0B00, 0x0B7F)], "taml": [(0x0B80, 0x0BFF)], "telu": [(0x0C00, 0x0C7F)], "knda": [(0x0C80, 0x0CFF)],
    "mlym": [(0x0D00, 0x0D7F)], "arab": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
}
LANG_SCRIPTS = {"hi": ["deva"], "mr": ["deva"], "mai": ["deva"], "kok": ["deva"], "ne": ["deva"], "bho": ["deva"],
                "bn": ["beng"], "as": ["beng"], "gu": ["gujr"], "pa": ["guru"], "ta": ["taml"], "te": ["telu"], "kn": ["knda"],
                "ml": ["mlym"], "or": ["orya"], "ur": ["arab"], "sd": ["arab"], "ks": ["arab", "deva"]}


def in_expected_script(text, lang):
    """True if >=50% of the letters are in the language's script(s). Latin-script langs (en) always pass."""
    scripts = LANG_SCRIPTS.get(lang)
    if not scripts:
        return True
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    ranges = [r for sc in scripts for r in SCRIPT_RANGES[sc]]
    hit = sum(1 for ch in letters if any(a <= ord(ch) <= b for a, b in ranges))
    return hit / len(letters) >= 0.5


def canon(s):
    return json.dumps(json.loads(s) if isinstance(s, str) else s, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def generic(g):
    """An order with no items, no unmatched products and no cues (bare not_an_order / cancel_order). Many unrelated
    messages share this exact gold, so holding it out by gold string would delete the whole class from training."""
    return not g["items"] and not g["unmatched"] and all(g.get(k) is None for k in ("customer_name", "fulfilment", "when", "payment"))


def main():
    judged = []
    for f in sorted(glob.glob(str(ROOT / "data/synth/judged_*.jsonl"))):
        judged += [json.loads(l) for l in open(f)]
    ok = [r for r in judged if r.get("judge", {}).get("faithful") is True]
    wrong_script = [r for r in ok if not in_expected_script(r["prompt"], lang_family(r["lang"]))]
    ok = [r for r in ok if in_expected_script(r["prompt"], lang_family(r["lang"]))]
    print("dropped (not in the language's script):", len(wrong_script), Counter(lang_family(r["lang"]) for r in wrong_script).most_common(8))
    print("judged", len(judged), "faithful", len(ok), Counter(str(r.get("judge", {}).get("faithful")) for r in judged))
    by_lang = defaultdict(list)
    for r in ok:
        by_lang[lang_family(r["lang"])].append(r)

    # silver: held-out source orders (canonical gold) per language. Generic golds are never held out (see generic()).
    silver_path = ROOT / "eval/testset_silver.jsonl"
    if os.environ.get("REUSE_SILVER") and silver_path.exists():  # keep the already 2nd-pass-verified silver rows
        silver = [s for s in map(json.loads, open(silver_path)) if not generic(s["gold"])]
        held_gold = {canon(s["gold"]) for s in silver}
    else:
        held_gold, silver = set(), []
        for lang in sorted(by_lang):
            rs = by_lang[lang][:]
            rng.shuffle(rs)
            for r in rs:
                if sum(1 for s in silver if s["bucket"] == lang) >= SILVER_PER_LANG:
                    break
                g = json.loads(r["completion"])
                if generic(g) or canon(g) in held_gold:
                    continue
                held_gold.add(canon(g))
                silver.append({"id": f"s{len(silver):04d}", "bucket": lang, "text": r["prompt"], "gold": g})

    # multilingual train pool: everything whose source order is not held out
    per_lang = N_MULTI // len(by_lang)
    multi = []
    for lang in sorted(by_lang):
        rs = [r for r in by_lang[lang] if canon(r["completion"]) not in held_gold]
        rng.shuffle(rs)
        multi += rs[:per_lang]

    # Hinglish generator rows, excluding any message whose gold order is held out
    hing = []
    for f in ["data/synth/synth_606.jsonl", "data/synth/synth_505.jsonl"]:
        for l in open(ROOT / f):
            r = json.loads(l)
            if canon(r["completion"]) in held_gold:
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
    acts = Counter(json.loads(r["completion"])["action"] for r in train)
    print("train actions", dict(acts))
    assert all(acts[a] > 0 for a in ("new_order", "add_items", "remove_items", "update_items", "cancel_order", "not_an_order")), "an action class is missing from training"


if __name__ == "__main__":
    main()
