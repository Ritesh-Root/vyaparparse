"""Re-attach our exact gold labels to Adaption-localized messages, keeping only translations that
provably preserved every number.

Usage: uv run python data/join_localized.py data/raw/loc202.jsonl data/synth/loc202_verified.jsonl
Output rows: {"prompt": translated message, "completion": gold JSON, "lang": code}
"""
import json
import re
import sys
from collections import Counter

# native-script digits -> ASCII
DIGITS = {}
for base in [0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66]:
    for i in range(10):
        DIGITS[chr(base + i)] = str(i)
WORD_QTY = re.compile(r"\b(paav|pav|aadha|adha|aadhi|half|quarter|sawa|dedh|dhai|dhaai|paune|darjan|dozen|tray|teen paav|"
                      r"ek|do|teen|char|paanch|chhe|saat|aath|das|barah|pandrah|bees|nahi)\b", re.I)


def nums(text):
    t = "".join(DIGITS.get(ch, ch) for ch in text)
    return Counter(re.findall(r"\d+(?:\.\d+)?", t))


def main():
    src_path, out_path = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src_path)]
    src = {r["translation_join_id"]: r for r in rows if r["target_language_code"] == "original"}
    kept, why = [], Counter()
    for r in rows:
        if r["target_language_code"] == "original":
            continue
        s = src[r["translation_join_id"]]
        if WORD_QTY.search(s["original_prompt"]):
            why["source has word quantities"] += 1
            continue
        if nums(s["original_prompt"]) != nums(r["original_prompt"]):
            why["numbers changed"] += 1
            continue
        kept.append({"prompt": r["original_prompt"].strip(), "completion": s["original_completion"], "lang": r["target_language_code"]})
    with open(out_path, "w") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} / {sum(why.values()) + len(kept)}; rejected: {dict(why)}")
    print("by lang:", dict(Counter(k['lang'] for k in kept)))


if __name__ == "__main__":
    main()
