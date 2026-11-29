"""Partition fresh generator rows into upload sources for the week-2 Adaption runs.

  adapt_src.jsonl     10,000 rows (any)            -> Adaptive Data adapt (prompt_rephrase); gold re-attached by row
  newlang_src.jsonl    8,000 digit-only rows       -> translate/localize into NEW languages (number check is reliable)
  cue_src.jsonl          800 digit-only rows with a delivery/payment/timing cue -> localize to the 10 IN pairs

Each row: {"message": ..., "gold": <compact JSON string>}
Usage: uv run python data/make_sources.py data/synth/synth_505.jsonl
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from join_localized import has_word_qty  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    random.Random(505).shuffle(rows)
    digit_only = [r for r in rows if not has_word_qty(r["prompt"])]
    cue = [r for r in digit_only if any(json.loads(r["completion"])[k] for k in ("fulfilment", "payment", "when"))]
    used = set()

    def take(pool, n):
        out = []
        for r in pool:
            if len(out) == n:
                break
            if r["prompt"] in used:
                continue
            used.add(r["prompt"])
            out.append(r)
        return out

    parts = {"cue_src": take(cue, 800), "newlang_src": take(digit_only, 8000), "adapt_src": take(rows, 10000)}
    out = ROOT / "data/splits"
    for name, part in parts.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({"message": r["prompt"], "gold": json.dumps(json.loads(r["completion"]), ensure_ascii=False,
                                                                                 separators=(",", ":"))}, ensure_ascii=False) + "\n")
        print(f"{name:12s} {len(part)}")
    print("pool sizes: all", len(rows), "digit_only", len(digit_only), "cue", len(cue))


if __name__ == "__main__":
    main()
