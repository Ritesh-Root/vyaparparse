"""Semantic fidelity judge (verifier, never a labeler) using an Adaption-hosted model.

For each row {"prompt": <customer message, any language/script>, "completion": <OUR gold order JSON>} the judge decides
whether the message asks for exactly that order. Rows judged unfaithful are dropped from training.

Usage: uv run --env-file .env python data/judge_rows.py <in.jsonl> <out.jsonl> [--model qwen3.5-397b] [--workers 12]
Output rows = input rows + {"judge": {"faithful": bool, "problem": str}}.
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaption import Adaption  # noqa: E402
from vyapar.spec import CATALOG  # noqa: E402

CAT = "; ".join(f"{k}={v[0]} ({v[1]})" for k, v in CATALOG.items())
INSTR = f"""You verify training data for a grocery-order parser. You get a customer's WhatsApp message to an Indian kirana shop
(it may be in any Indian language or script, Hinglish, or English) and a JSON order that is claimed to be its correct reading.
Catalog sku=meaning (unit): {CAT}.
Quantities in the JSON are in the sku's unit (e.g. 0.25 kg = 250 g = paav kilo; 12 pcs = 1 dozen; 1 tray eggs = 30). qty null means the
message gives no quantity or only a money amount. fulfilment home = asks to send/deliver; pickup = will collect. when asap/today/tomorrow.
payment cash/upi/udhaar(credit). unmatched = requested products not in the catalog. action new_order/add_items/remove_items/update_items/
cancel_order/not_an_order.

Decide if the message, read naturally by a shopkeeper, asks for EXACTLY this order: same action, every item present with the same quantity,
no extra requested items, and the same delivery/timing/payment/name cues (a cue present in the message but null in the JSON, or vice
versa, is a mismatch). Ignore spelling, script, politeness and word order. Reply with ONLY a JSON object:
{{"faithful": true|false, "problem": "<empty if faithful, else the specific mismatch>"}}"""


MAX_TOK = 8000


def judge(c, model, row):
    msg = f"MESSAGE:\n{row['prompt']}\n\nCLAIMED ORDER JSON:\n{row['completion']}"
    for attempt in range(5):
        try:
            r = c.responses.create(model=model, instructions=INSTR, input=msg, temperature=0, max_output_tokens=MAX_TOK)
            txt = "".join(getattr(x, "text", "") for o in r.output if o.type == "message" for x in o.content)
            m = re.search(r"\{.*\}", txt, re.S)
            try:
                v = json.loads(m.group(0)) if m else None
            except Exception:  # noqa: BLE001
                v = None
            if v is None:  # truncated reply: recover the verdict field if present
                f = re.search(r'"faithful"\s*:\s*(true|false)', txt)
                v = {"faithful": (f.group(1) == "true") if f else None, "problem": ("truncated: " if f else "unparseable: ") + txt[:120]}
            v["cost"] = float(getattr(r.usage, "cost", 0) or 0)
            return v
        except Exception as e:  # noqa: BLE001
            err = str(e)[:160]
            time.sleep(4 * (attempt + 1))
    return {"faithful": None, "problem": "error: " + err, "cost": 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", default="qwen3.5-397b")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=8000)
    a = ap.parse_args()
    global MAX_TOK
    MAX_TOK = a.max_tokens
    c = Adaption()
    rows = [json.loads(l) for l in open(a.inp)]
    done = {}
    if Path(a.out).exists():  # resume
        for l in open(a.out):
            r = json.loads(l)
            done[(r["prompt"], r["completion"])] = r
    todo = [r for r in rows if (r["prompt"], r["completion"]) not in done]
    print(f"{len(rows)} rows, {len(done)} already judged, {len(todo)} to go", flush=True)
    t0, n = time.time(), 0
    with open(a.out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        for r, v in zip(todo, ex.map(lambda r: judge(c, a.model, r), todo)):
            f.write(json.dumps({**r, "judge": v}, ensure_ascii=False) + "\n")
            n += 1
            if n % 200 == 0:
                print(f"  {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    allr = [json.loads(l) for l in open(a.out)]
    from collections import Counter
    print("verdicts:", dict(Counter(str(r["judge"]["faithful"]) for r in allr)), "cost_usd", round(sum(r["judge"].get("cost", 0) for r in allr), 3))


if __name__ == "__main__":
    main()
