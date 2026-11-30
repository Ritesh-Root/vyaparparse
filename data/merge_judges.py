"""Combine two independent judge passes: a row is faithful only if BOTH passes say faithful=true.
Usage: uv run python data/merge_judges.py data/synth/judgedA_v3.jsonl data/synth/judgedB_v3.jsonl data/synth/judged_v3.jsonl
"""
import json, sys
from collections import Counter
a = {(r["prompt"], r["completion"]): r for r in map(json.loads, open(sys.argv[1]))}
b = {(r["prompt"], r["completion"]): r for r in map(json.loads, open(sys.argv[2]))}
out, c = [], Counter()
for k, ra in a.items():
    rb = b.get(k)
    fa, fb = ra["judge"]["faithful"], (rb["judge"]["faithful"] if rb else None)
    f = True if (fa is True and fb is True) else (False if (fa is False or fb is False) else None)
    c[(str(fa), str(fb))] += 1
    out.append({**ra, "judge": {"faithful": f, "passA": fa, "passB": fb,
                                "problem": ra["judge"].get("problem") or (rb or {}).get("judge", {}).get("problem", "")}})
with open(sys.argv[3], "w") as fh:
    for r in out:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("pairs (passA, passB):", dict(c))
print("final:", Counter(str(r["judge"]["faithful"]) for r in out))
