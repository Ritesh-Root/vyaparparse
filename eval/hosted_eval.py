"""Score Adaption-hosted frontier models on the frozen test sets (same prompt, temperature 0).

Usage: uv run --env-file .env python eval/hosted_eval.py qwen3.5-397b deepseek-v4-flash ...
Writes eval/runs/hosted/<model>_t1.jsonl / _t2.jsonl + .score.json and prints a summary.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from adaption import Adaption  # noqa: E402
from vyapar.spec import build_prompt  # noqa: E402
import score  # noqa: E402

c = Adaption()
OUT = ROOT / "eval/runs/hosted"
OUT.mkdir(parents=True, exist_ok=True)


def ask(model, text):
    for attempt in range(5):
        try:
            r = c.responses.create(model=model, input=build_prompt(text), temperature=0, max_output_tokens=4000)
            out = "".join(getattr(x, "text", "") for o in r.output if o.type == "message" for x in o.content)
            return out.strip(), float(getattr(r.usage, "cost", 0) or 0)
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]
            time.sleep(5 * (attempt + 1))
    return f"ERROR: {err}", 0.0


def main():
    summary = {}
    for model in sys.argv[1:]:
        for ts, path in [("t1", ROOT / "eval/testset.jsonl"), ("t2", ROOT / "eval/testset_v2.jsonl")]:
            if ts not in os.environ.get("SETS", "t1,t2").split(","):
                continue
            rows = [json.loads(l) for l in open(path)]
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(lambda r: ask(model, r["text"]), rows))
            fp = OUT / f"{model}_{ts}.jsonl"
            with open(fp, "w") as f:
                for r, (raw, _) in zip(rows, res):
                    f.write(json.dumps({**r, "raw": raw}, ensure_ascii=False) + "\n")
            overall, per_bucket, _ = score.report(str(fp))
            json.dump({"overall": overall, "per_bucket": per_bucket, "cost_usd": sum(cst for _, cst in res)},
                      open(str(fp).replace(".jsonl", ".score.json"), "w"), indent=2)
            summary[f"{model}_{ts}"] = round(overall["exact_match"] * 100, 1)
            print(model, ts, "EM", summary[f"{model}_{ts}"], "errors", sum(raw.startswith("ERROR") for raw, _ in res),
                  "cost", round(sum(cst for _, cst in res), 3), flush=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
