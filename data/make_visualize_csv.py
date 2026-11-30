"""Make a flat CSV of the training set for Adaption Visualize (web app only, no API).

Usage: uv run python data/make_visualize_csv.py [--src PATH] [--out PATH] [--sample N] [--seed S]

Input  data/splits/v3_train.jsonl if it exists, else data/splits/v2_train.jsonl
       (rows: prompt, completion, message, and lang where present).
Output data/splits/v3_visualize.csv with columns:
  message     the customer's WhatsApp message, exactly as trained on
  order_json  the gold order (compact JSON): action, items[{sku, qty}], unmatched, customer_name, fulfilment, when, payment
  language    readable language name, e.g. "Hindi", "Tamil", "Hinglish / Romanised Hindi"
  script      writing system read from the message's Unicode blocks, e.g. "Latin", "Devanagari", "Mixed (Latin+Devanagari)"
  n_items     number of items in the gold order
  action      gold action: new_order, add_items, remove_items, update_items, cancel_order, not_an_order
  has_cue     "yes" if any of fulfilment / when / payment is set in the gold order, else "no"
  source      "generator" (rule-based Hinglish generator, labels correct by construction) or
              "adaption-localized-verified" (Adaption localize/translate output with our gold label re-attached,
              kept only after the number-preservation check; v3 rows also passed the calibrated semantic judge)

v2 rows carry no `lang` field. For them the language is recovered by matching the message against the localize
outputs that went into v2 (data/synth/loc202_verified.jsonl, loc404_verified.jsonl); unmatched v2 rows are generator
rows. The run also prints a CHECK line for Latin-only rows labelled as a non-Latin-script language. Stdlib only.
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/splits"

LANG_NAMES = {
    "hi": "Hindi", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "ta": "Tamil", "te": "Telugu",
    "kn": "Kannada", "pa": "Punjabi", "ml": "Malayalam", "en": "English (India)", "kok": "Konkani",
    "mai": "Maithili", "or": "Odia", "as": "Assamese", "ur": "Urdu", "bho": "Bhojpuri", "ne": "Nepali",
    "sd": "Sindhi", "ks": "Kashmiri", "hinglish": "Hinglish / Romanised Hindi",
}
GENERATOR_LANG = "hinglish-roman"

# (first, last, name) Unicode ranges; Bengali block is shared by Bengali and Assamese.
SCRIPT_RANGES = [
    (0x0041, 0x005A, "Latin"), (0x0061, 0x007A, "Latin"), (0x00C0, 0x024F, "Latin"),
    (0x0900, 0x097F, "Devanagari"), (0xA8E0, 0xA8FF, "Devanagari"),
    (0x0980, 0x09FF, "Bengali-Assamese"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Odia"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0600, 0x06FF, "Perso-Arabic"), (0x0750, 0x077F, "Perso-Arabic"), (0x08A0, 0x08FF, "Perso-Arabic"),
    (0xFB50, 0xFDFF, "Perso-Arabic"), (0xFE70, 0xFEFF, "Perso-Arabic"),
]
TOKEN_SPLIT = re.compile(r"[\s,.;:!?()\[\]{}\"'/\\|*+=<>~_-]+")  # not \w: it drops Indic vowel signs

V2_LOCALIZED = [ROOT / "data/synth/loc202_verified.jsonl", ROOT / "data/synth/loc404_verified.jsonl"]
NATIVE_LATIN = {"English (India)", "Hinglish / Romanised Hindi"}

COLUMNS = ["message", "order_json", "language", "script", "n_items", "action", "has_cue", "source"]


def char_script(ch):
    cp = ord(ch)
    for lo, hi, name in SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return None


def detect_script(text):
    """Script of each word (2+ script characters), then: one script -> its name; 2+ -> "Mixed (X+Latin)"."""
    words = Counter()
    for tok in TOKEN_SPLIT.split(text):
        chars = Counter(s for s in map(char_script, tok) if s)
        if sum(chars.values()) >= 2:
            words[chars.most_common(1)[0][0]] += 1
    if not words:
        return "None"
    top = [name for name, _ in words.most_common(2)]
    if len(top) == 1:
        return top[0]
    top.sort(key=lambda n: n == "Latin")  # Latin last, so Latin+Devanagari and Devanagari+Latin merge
    return "Mixed (" + "+".join(top) + ")"


def language_name(code):
    if not code or code == GENERATOR_LANG:
        return LANG_NAMES["hinglish"]
    fam = code.split("-")[0]  # hi-Deva-IN -> hi ; sd -> sd
    return LANG_NAMES.get(fam, fam)


def recovered_langs():
    """message -> lang for v2 rows (which have no lang), from the localize outputs that went into v2 only.
    Later translate files are left out on purpose: some of their rows are Hinglish sources returned unchanged."""
    out = {}
    for f in V2_LOCALIZED:
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("lang"):
                    out.setdefault(r["prompt"], r["lang"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", help="training jsonl (default: v3_train.jsonl, else v2_train.jsonl)")
    ap.add_argument("--out", default=str(SPLITS / "v3_visualize.csv"))
    ap.add_argument("--sample", type=int, default=0, help="keep a random N rows (0 = all), if the upload is too big")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.src:
        src = Path(a.src)
    elif (SPLITS / "v3_train.jsonl").exists():
        src = SPLITS / "v3_train.jsonl"
    else:
        src = SPLITS / "v2_train.jsonl"
        print("NOTE: v3_train.jsonl not found, using v2_train.jsonl. Re-run once v3 is built.", file=sys.stderr)

    with open(src, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    lang_map = recovered_langs() if any(not r.get("lang") for r in rows) else {}

    if a.sample and a.sample < len(rows):
        rows = random.Random(a.seed).sample(rows, a.sample)

    out_rows = []
    for r in rows:
        gold = json.loads(r["completion"])
        msg = r.get("message") or r["prompt"].rsplit("CUSTOMER MESSAGE:\n", 1)[-1]
        lang = r.get("lang") or lang_map.get(msg)
        source = "generator" if (not lang or lang == GENERATOR_LANG) else "adaption-localized-verified"
        cue = any(gold.get(k) is not None for k in ("fulfilment", "when", "payment"))
        out_rows.append({
            "message": msg,
            "order_json": json.dumps(gold, ensure_ascii=False, separators=(",", ":")),
            "language": language_name(lang),
            "script": detect_script(msg),
            "n_items": len(gold.get("items") or []),
            "action": gold.get("action"),
            "has_cue": "yes" if cue else "no",
            "source": source,
        })

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # plain UTF-8, no BOM: a BOM would turn the first column name into "\ufeffmessage" in some upload parsers
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerows(out_rows)

    print(f"wrote {len(out_rows)} rows from {src.name} -> {out}")
    print("languages:", len({r['language'] for r in out_rows}), Counter(r["language"] for r in out_rows).most_common())
    print("source:", Counter(r["source"] for r in out_rows).most_common())
    print("script:", Counter(r["script"] for r in out_rows).most_common(12))
    odd = Counter(r["language"] for r in out_rows if r["script"] == "Latin" and r["language"] not in NATIVE_LATIN)
    if odd:
        print("CHECK: Latin-only rows labelled as a non-Latin-script language (copied or romanised?):", odd.most_common())


if __name__ == "__main__":
    main()
