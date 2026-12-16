"""Build the public VyaparParse dataset release (message + gold order JSON, not the long prompt).

Splits:
  train.jsonl                24,500  v2 training rows (synthetic Hinglish + verified localized)
  validation.jsonl              500  held-out rows from the same mix
  localized_verified.jsonl   18,737  every Adaption-localized row that passed the number-preservation check
  test_set_1.jsonl              101  hand-written, frozen before any training data existed
  test_set_2_blind.jsonl        102  hand-written, frozen before the v2 data rules were written
Output: release/dataset/
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vyapar.spec import CATALOG, SCHEMA, SYSTEM_PROMPT  # noqa: E402
sys.path.insert(0, str(ROOT / "release"))
from mask_phones import mask  # noqa: E402  (never publish live phone numbers)

OUT = ROOT / "release/dataset"
OUT.mkdir(parents=True, exist_ok=True)

lang_of = {}
for line in open(ROOT / "data/synth/loc404_verified.jsonl"):
    r = json.loads(line)
    lang_of[mask(r["prompt"].strip())] = r["lang"]


def row(message, completion):
    m = mask(message.strip())
    lang = lang_of.get(m, "hinglish-roman")
    return {"message": m, "order": json.loads(completion), "language": lang,
            "source": "adaption-localized-verified" if lang != "hinglish-roman" else "synthetic-by-construction"}


def write(name, rows):
    with open(OUT / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name:28s} {len(rows):6d}")


for split, src in [("train", "v2_train"), ("validation", "v2_val")]:
    write(f"{split}.jsonl", [row(r["message"], r["completion"]) for r in map(json.loads, open(ROOT / f"data/splits/{src}.jsonl"))])

write("localized_verified.jsonl", [{"message": mask(r["prompt"].strip()), "order": json.loads(r["completion"]), "language": r["lang"],
                                    "source": "adaption-localized-verified"}
                                   for r in map(json.loads, open(ROOT / "data/synth/loc404_verified.jsonl"))])
for name, src in [("test_set_1.jsonl", "eval/testset.jsonl"), ("test_set_2_blind.jsonl", "eval/testset_v2.jsonl")]:
    write(name, [{"id": r["id"], "category": r["bucket"], "message": r["text"], "order": r["gold"]} for r in map(json.loads, open(ROOT / src))])

json.dump(SCHEMA, open(OUT / "order_schema.json", "w"), indent=2)
json.dump({k: {"description": v[0], "unit": v[1]} for k, v in CATALOG.items()}, open(OUT / "catalog.json", "w"), indent=2)
(OUT / "system_prompt.txt").write_text(SYSTEM_PROMPT)
