"""Turn generated (message, gold JSON) rows into training rows with the frozen prompt.

Usage: uv run python data/build_split.py <out_name> <src.jsonl> [<src2.jsonl> ...] [--val 200]
Writes data/splits/<out_name>_train.jsonl and data/splits/<out_name>_val.jsonl.
Each row: {"prompt": build_prompt(message), "completion": compact gold JSON, "message": message}
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vyapar.spec import build_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_name")
    ap.add_argument("srcs", nargs="+")
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = []
    for src in a.srcs:
        for line in open(src):
            r = json.loads(line)
            g = json.loads(r["completion"])
            rows.append({"prompt": build_prompt(r["prompt"]),
                         "completion": json.dumps(g, ensure_ascii=False, separators=(",", ":")),
                         "message": r["prompt"]})
    random.Random(a.seed).shuffle(rows)
    val, train = rows[: a.val], rows[a.val:]
    out = ROOT / "data/splits"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val)]:
        with (out / f"{a.out_name}_{name}.jsonl").open("w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"train {len(train)}  val {len(val)}  -> {out}/{a.out_name}_*.jsonl")


if __name__ == "__main__":
    main()
