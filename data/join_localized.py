"""Re-attach our exact gold labels to Adaption-localized messages, keeping only translations that
provably preserved every number.

Usage: uv run python data/join_localized.py data/raw/loc202.jsonl data/synth/loc202_verified.jsonl
Output rows: {"prompt": translated message, "completion": gold JSON, "lang": code}
"""
import json
import re
import sys
from collections import Counter

import unicodedata


def _ascii_digit(ch):
    """Any Unicode decimal digit (Devanagari २, Bengali ২, Tamil ௨, ...) -> ASCII; other chars unchanged."""
    d = unicodedata.decimal(ch, None)
    return str(d) if d is not None else ch
WORD_QTY = re.compile(r"\b(paav|pav|aadha|adha|aadhi|half|quarter|sawa|dedh|dhai|dhaai|paune|darjan|dozen|tray|teen paav|"
                      r"ek|teen|char|paanch|chhe|saat|aath|das|barah|pandrah|bees|nahi|"
                      # regional number words emitted by generator v2 (translators reinterpret these)
                      r"oru|ekta|okati|rendu|duto|don|be|moonu|tinte|tran|naalu|charte|chaar|naalugu|anju|paanchta|paach|aidu|"
                      r"aaru|chhoyta|saha|cha|pathu|dosh|daha)\b", re.I)
# "do" is 2 ("do kilo", "do maggi") but also the verb "give/do" ("bhej do", "kar do"). Only the number sense is a word quantity.
DO_VERB_BEFORE = re.compile(r"\b(bhej|de|kar|rakh|bata|daal|dal|likh|jod|hata|bhijwa|nikaal|nikal|pahucha|mila|dikha|check|cancel|"
                            r"add|plus|bana|bhejwa|pack|lag|chhod|bol|samjha|confirm|deliver|send)\s+do\b", re.I)


def has_word_qty(text):
    if WORD_QTY.search(text):
        return True
    n_do = len(re.findall(r"\bdo\b", text, re.I))
    return n_do > len(DO_VERB_BEFORE.findall(text))


def nums(text):
    t = "".join(_ascii_digit(ch) for ch in text)
    return Counter(re.findall(r"\d+(?:\.\d+)?", t))


def main():
    src_path, out_path = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src_path)]
    def is_orig(r):
        return r.get("target_language_code") in (None, "", "original")

    if "translation_join_id" in rows[0]:  # older export format
        src = {r["translation_join_id"]: r for r in rows if is_orig(r)}
        key = lambda r: r["translation_join_id"]  # noqa: E731
    else:  # newer format: translations point at their source via parent_uuid
        src = {r["uuid"]: r for r in rows if is_orig(r)}
        key = lambda r: r.get("parent_uuid")  # noqa: E731
    kept, why = [], Counter()
    for r in rows:
        if is_orig(r):
            continue
        s = src.get(key(r))
        if s is None:
            why["no source row"] += 1
            continue
        if has_word_qty(s["original_prompt"]):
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
