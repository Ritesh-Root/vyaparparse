"""Batched semantic fidelity judge (verifier, never a labeler): 20 rows per Responses API call to fit the rate limit.

Usage: uv run --env-file .env python data/judge_batch.py <in.jsonl> <out.jsonl> [--model deepseek-v4-flash] [--batch 20] [--workers 4]
Input rows: {"prompt": message, "completion": gold JSON, ...}. Output = input + {"judge": {"faithful": bool|None, "problem": str}}.
Resumable: rows already in <out.jsonl> are skipped.
"""

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
from adaption import Adaption  # noqa: E402
from judge_rows import INSTR  # noqa: E402  (same rubric as the single-row judge)

BATCH_INSTR = INSTR.replace(
    'Reply with ONLY a JSON object:\n{"faithful": true|false, "problem": "<empty if faithful, else the specific mismatch>"}',
    "You will receive several numbered cases. Judge each independently. Reply with ONLY a JSON array, one object per case, in order:\n"
    '[{"i": <case number>, "faithful": true|false, "problem": "<empty if faithful, else the specific mismatch>"}, ...]')
assert BATCH_INSTR != INSTR, "rubric replacement failed"
BRIEF = ("\n\nBe efficient: check each case quickly (items, quantities, action, cues) and do not deliberate at length. "
         "Keep your reasoning under 150 words per case.")
lock = threading.Lock()


def judge_batch(c, model, rows, max_tok, brief=False):
    body = "\n\n".join(f"### CASE {i}\nMESSAGE:\n{r['prompt']}\nCLAIMED ORDER JSON:\n{r['completion']}" for i, r in enumerate(rows, 1))
    for attempt in range(8):
        try:
            resp = c.responses.create(model=model, instructions=BATCH_INSTR + (BRIEF if brief else ""), input=body, temperature=0, max_output_tokens=max_tok)
            txt = "".join(getattr(x, "text", "") for o in resp.output if o.type == "message" for x in o.content)
            m = re.search(r"\[.*\]", txt, re.S)
            arr = json.loads(m.group(0)) if m else []
            by_i = {int(a.get("i", 0)): a for a in arr if isinstance(a, dict)}
            cost = float(getattr(resp.usage, "cost", 0) or 0) / len(rows)
            out = []
            for i in range(1, len(rows) + 1):
                a = by_i.get(i)
                f = a.get("faithful") if a else None
                out.append({"faithful": f if isinstance(f, bool) else None, "problem": (a or {}).get("problem", "missing in batch reply"), "cost": cost})
            return out
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            wait = 60 if "429" in msg else 5 * (attempt + 1)
            m = re.search(r"Retry after (\d+)", msg)
            if m:
                wait = int(m.group(1)) + 2
            time.sleep(wait)
    return [{"faithful": None, "problem": "error after retries", "cost": 0.0} for _ in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", default="deepseek-v4-flash")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--brief", action="store_true", help="ask the judge to reason briefly (much faster under the token-rate limit)")
    a = ap.parse_args()
    c = Adaption()
    rows = [json.loads(l) for l in open(a.inp)]
    done = set()
    if Path(a.out).exists():
        done = {(r["prompt"], r["completion"]) for r in map(json.loads, open(a.out))}
    todo = [r for r in rows if (r["prompt"], r["completion"]) not in done]
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to judge in {len(batches)} batches", flush=True)
    t0 = time.time()
    n = [0]

    def work(b):
        res = judge_batch(c, a.model, b, a.max_tokens, a.brief)
        with lock, open(a.out, "a") as f:
            for r, v in zip(b, res):
                f.write(json.dumps({**r, "judge": v}, ensure_ascii=False) + "\n")
            n[0] += len(b)
            if n[0] % 1000 < a.batch:
                print(f"  {n[0]}/{len(todo)} rows, {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, batches))
    from collections import Counter
    allr = [json.loads(l) for l in open(a.out)]
    print("verdicts:", dict(Counter(str(r["judge"]["faithful"]) for r in allr)), "cost_usd", round(sum(r["judge"].get("cost", 0) for r in allr), 3))


if __name__ == "__main__":
    main()
