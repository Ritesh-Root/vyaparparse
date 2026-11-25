"""Deterministic scorer: structure channel + semantic channel + per-bucket breakdown.

Usage: uv run python eval/score.py eval/runs/<run>.jsonl
Each line of a run file: {"id", "bucket", "text", "gold", "raw"} where raw is the model's text output.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import jsonschema

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from vyapar.spec import SCHEMA  # noqa: E402

SCALARS = ["action", "fulfilment", "when", "payment", "customer_name"]
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def parse(raw: str):
    """Return (strict_obj, lenient_obj). Strict: whole output is JSON. Lenient: first {...} block."""
    strict = lenient = None
    try:
        strict = json.loads(raw.strip())
    except Exception:
        pass
    if strict is not None:
        return strict, strict
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            lenient = json.loads(m.group(0))
        except Exception:
            pass
    return None, lenient


def _qty_eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:
        return False


HONORIFICS = re.compile(r"\b(ji|bhai|bhaiya|aunty|auntie|uncle|didi|sir|madam|mrs?\.?|ms\.?)\b", re.I)


def _norm_name(s):
    return " ".join(HONORIFICS.sub(" ", s.lower()).split())


def _name_eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    if not isinstance(a, str):
        return False
    a, b = _norm_name(a), _norm_name(b)
    return a == b or SequenceMatcher(None, a, b).ratio() >= 0.8


def _items(obj):
    out = []
    for it in obj.get("items") or []:
        if isinstance(it, dict):
            out.append((it.get("sku"), it.get("qty")))
    return out


def item_match(pred, gold):
    """Greedy multiset matching. Returns (tp_full, tp_sku, n_pred, n_gold)."""
    g_left = list(gold)
    tp_full = 0
    for s, q in pred:
        for j, (gs, gq) in enumerate(g_left):
            if s == gs and _qty_eq(q, gq):
                tp_full += 1
                g_left.pop(j)
                break
    tp_sku = sum((Counter(s for s, _ in pred) & Counter(s for s, _ in gold)).values())
    return tp_full, tp_sku, len(pred), len(gold)


def unmatched_eq(pred, gold):
    if not isinstance(pred, list) or len(pred) != len(gold):
        return False
    return all(any(_name_eq(p, g) for p in pred) for g in gold)


def score_row(raw, gold):
    strict, obj = parse(raw)
    r = {"valid_json_strict": strict is not None, "valid_json": obj is not None, "schema_valid": False}
    if not isinstance(obj, dict):
        obj = {}
        r["valid_json"] = False
    else:
        r["schema_valid"] = VALIDATOR.is_valid(obj)

    pi, gi = _items(obj), _items(gold)
    r["tp_full"], r["tp_sku"], r["n_pred"], r["n_gold"] = item_match(pi, gi)
    r["items_exact"] = r["tp_full"] == len(gi) == len(pi)

    for k in SCALARS:
        eq = _name_eq if k == "customer_name" else (lambda a, b: a == b)
        r[f"f_{k}"] = eq(obj.get(k), gold[k])
    r["f_unmatched"] = unmatched_eq(obj.get("unmatched", []), gold["unmatched"])

    # null accuracy: every place gold says null, did the model also say null?
    null_slots = [(k, obj.get(k)) for k in ["fulfilment", "when", "payment", "customer_name"] if gold[k] is None]
    gold_null_qty = [s for s, q in gi if q is None]
    pred_qty = dict(pi)
    null_slots += [(s, pred_qty.get(s, "MISSING")) for s in gold_null_qty]
    r["null_total"] = len(null_slots)
    r["null_correct"] = sum(1 for _, v in null_slots if v is None)

    r["exact"] = r["items_exact"] and r["f_unmatched"] and all(r[f"f_{k}"] for k in SCALARS)
    return r


def f1(tp, npred, ngold):
    p = tp / npred if npred else (1.0 if ngold == 0 else 0.0)
    rc = tp / ngold if ngold else (1.0 if npred == 0 else 0.0)
    return 2 * p * rc / (p + rc) if p + rc else 0.0


def aggregate(rows):
    n = len(rows)
    agg = {
        "n": n,
        "valid_json_strict": sum(r["valid_json_strict"] for r in rows) / n,
        "valid_json": sum(r["valid_json"] for r in rows) / n,
        "schema_valid": sum(r["schema_valid"] for r in rows) / n,
        "exact_match": sum(r["exact"] for r in rows) / n,
        "item_f1": f1(sum(r["tp_full"] for r in rows), sum(r["n_pred"] for r in rows), sum(r["n_gold"] for r in rows)),
        "sku_f1": f1(sum(r["tp_sku"] for r in rows), sum(r["n_pred"] for r in rows), sum(r["n_gold"] for r in rows)),
    }
    nt = sum(r["null_total"] for r in rows)
    agg["null_accuracy"] = sum(r["null_correct"] for r in rows) / nt if nt else 1.0
    for k in SCALARS + ["unmatched"]:
        agg[f"acc_{k}"] = sum(r[f"f_{k}"] for r in rows) / n
    return agg


def report(path):
    data = [json.loads(l) for l in open(path)]
    scored = []
    for d in data:
        s = score_row(d["raw"], d["gold"])
        s["bucket"] = d["bucket"]
        s["id"] = d["id"]
        scored.append(s)
    overall = aggregate(scored)
    buckets = defaultdict(list)
    for s in scored:
        buckets[s["bucket"]].append(s)
    per_bucket = {b: aggregate(v) for b, v in buckets.items()}
    return overall, per_bucket, scored


def main():
    path = sys.argv[1]
    overall, per_bucket, scored = report(path)
    print(f"== {path}")
    print("STRUCTURE  valid_json(strict) {valid_json_strict:.1%}  valid_json {valid_json:.1%}  schema_valid {schema_valid:.1%}".format(**overall))
    print("SEMANTIC   exact_match {exact_match:.1%}  item_f1 {item_f1:.3f}  sku_f1 {sku_f1:.3f}  null_acc {null_accuracy:.1%}".format(**overall))
    print("FIELDS     " + "  ".join(f"{k[4:]} {overall[k]:.0%}" for k in overall if k.startswith("acc_")))
    print(f"\n{'bucket':<12}{'n':>4}{'EM':>8}{'itemF1':>8}{'schema':>8}{'null':>8}")
    for b, a in sorted(per_bucket.items()):
        print(f"{b:<12}{a['n']:>4}{a['exact_match']:>8.0%}{a['item_f1']:>8.2f}{a['schema_valid']:>8.0%}{a['null_accuracy']:>8.0%}")
    out = path.replace(".jsonl", ".score.json")
    json.dump({"overall": overall, "per_bucket": per_bucket}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
