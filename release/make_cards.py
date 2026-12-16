"""Write model cards (2B, 4B), the dataset card, and the prompt helper shipped with each model."""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "eval/runs/cloud_keep"
HF_USER, KG_USER = "Ritesist", "ritesh2006"
DATASET = f"{HF_USER}/vyaparparse-kirana-orders"


def s(name, t):
    return json.load(open(K / f"{name}_{t}.score.json"))


def pct(x):
    return f"{x * 100:.1f}%"


runs = {json.loads(l)["name"]: json.loads(l) for l in open(ROOT / "train/runs.jsonl")}

PROMPT_HELPER = (ROOT / "vyapar/spec.py").read_text()

USAGE = '''```python
# pip install -U "transformers>=4.57" accelerate
import json, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vyaparparse_prompt import build_prompt   # ships in this repo

repo = "{repo}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

msg = "bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"
chat = [{{"role": "user", "content": build_prompt(msg)}}]
inputs = tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False,
                                 return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
print(json.loads(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)))
# {{"action": "new_order", "items": [{{"sku": "atta", "qty": 2.5}}, {{"sku": "jeera", "qty": 0.25}}, {{"sku": "coriander", "qty": null}}],
#  "unmatched": [], "customer_name": null, "fulfilment": "home", "when": null, "payment": "udhaar"}}
```'''


def model_card(size):
    name = f"v2_{size.lower()}"
    base = f"Qwen/Qwen3.5-{size}"
    repo = f"{HF_USER}/VyaparParse-{size}"
    r = runs[name]
    hp = r["best_hyperparams"]
    rows = []
    for label, n in [(f"Qwen3.5-2B (untrained)", "base_2b"), (f"Qwen3.5-4B (untrained)", "base_4b"),
                     ("**VyaparParse-2B**", "v2_2b"), ("**VyaparParse-4B**", "v2_4b")]:
        a, b = s(n, "t1")["overall"], s(n, "t2")["overall"]
        rows.append(f"| {label} | {pct(a['exact_match'])} | {pct(b['exact_match'])} | {b['item_f1']:.3f} | {pct(b['null_accuracy'])} | {pct(b['schema_valid'])} |")
    pb1, pb2 = s(name, "t1")["per_bucket"], s(name, "t2")["per_bucket"]
    buckets = sorted(set(pb1) | set(pb2))
    brows = [f"| {bk} | {pct(pb1[bk]['exact_match']) if bk in pb1 else '–'} | {pct(pb2[bk]['exact_match']) if bk in pb2 else '–'} |" for bk in buckets]
    return f"""---
license: apache-2.0
base_model: {base}
language: [hi, en, mr, bn, gu, ta, te, kn, pa, ml]
pipeline_tag: text-generation
library_name: transformers
datasets: [{DATASET}]
tags: [structured-extraction, json, hinglish, indic, kirana, retail, order-parsing, adaption, autoscientist, lora-merged]
---

# VyaparParse-{size}

**Turns Indian kirana (grocery) WhatsApp orders, written in Hinglish, Hindi, or 9 other Indian languages, into a strict JSON order.**
Fine-tuned from [{base}](https://huggingface.co/{base}) with [Adaption](https://adaptionlabs.ai) AutoScientist for the
*Adaptive Intelligence Challenge* (Adaption × HackCulture).

> "bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"
> → 2.5 kg atta · 0.25 kg jeera · coriander (quantity not stated) · home delivery · on credit

It handles what general models get wrong: quantity words (*paav* = 0.25, *sawa* = 1.25, *dedh* = 1.5, *paune do* = 1.75, *dhai* = 2.5, *darjan* = 12),
regional number words (*rendu*, *duto*, *don*, *be*), money-only requests ("10 rupay ka" → qty `null`, never guessed),
phone/flat-number and price distractors, self-corrections ("10... nahi nahi 12"), add/remove/update/cancel requests,
non-orders (questions, complaints, payment confirmations), products outside the catalog, and implied delivery/payment cues.

## Results

Exact match = the whole JSON order is correct (every item, quantity, and field). Both test sets are hand-written and were
never used for training; Test Set 2 was frozen (sha256-pinned) before the v2 training-data rules were written.
Same prompt for every model, greedy decoding, Kaggle T4.

| Model | Test Set 1 EM (101) | **Test Set 2 EM, blind (102)** | Item F1 (TS2) | Null accuracy (TS2) | Schema-valid (TS2) |
|---|---|---|---|---|---|
{chr(10).join(rows)}

<details><summary>Per-category exact match for VyaparParse-{size}</summary>

| Category | Test Set 1 | Test Set 2 |
|---|---|---|
{chr(10).join(brows)}

</details>

## Usage

The model expects the frozen task prompt (catalog + rules) in a single user turn. `vyaparparse_prompt.py` in this repo builds it.

{USAGE.format(repo=repo)}

Output keys: `action` (new_order · add_items · remove_items · update_items · cancel_order · not_an_order), `items` [{{sku, qty}}],
`unmatched`, `customer_name`, `fulfilment` (home · pickup), `when` (asap · today · tomorrow), `payment` (cash · upi · udhaar).
Quantities are in each SKU's catalog unit (kg, l, pcs, packet, bunch). The schema is `order_schema.json` in the dataset repo.

## Training

- **Data**: 24,500 rows from [{DATASET}](https://huggingface.co/datasets/{DATASET}): 60% synthetic Hinglish/Romanised orders
  whose labels are correct by construction (the gold JSON is sampled first, then the message is rendered from it), and 40% the same kind of orders
  **localized by Adaption into 10 Indian locales** (hi, mr, bn, gu, ta, te, kn, pa, ml, en-IN). Every localized row passed an automatic
  number-preservation check. Of 49,600 translations, 2,013 (4%) silently changed a quantity and were discarded.
- **Recipe**: Adaption AutoScientist, {int(r['iterations'])} iterations, best iteration LoRA r={int(hp['lora_r'])}, alpha={int(hp['lora_alpha'])},
  {int(hp['n_epochs'])} epoch(s), lr {hp['learning_rate']}, cosine schedule, loss on completions only; AutoScientist win rate vs. base {pct(r['best_win_rate'])}.
  The LoRA was merged into the base weights for this release.

## Limitations

- Fixed 44-SKU catalog. Products outside it go to `unmatched`; for a different catalog, re-train with the generator.
- Weakest areas: number words in less-common languages, long rambling messages with several distractors, and native-script messages from
  languages with few training rows. Check quantities before charging customers.
- Synthetic plus machine-translated training data. It has not been validated on real shop chat logs.
- Not for financial, legal, or medical decisions.

## Citation / links

Dataset: [{DATASET}](https://huggingface.co/datasets/{DATASET}) · Kaggle: [{KG_USER}/vyaparparse-{size.lower()}](https://www.kaggle.com/models/{KG_USER}/vyaparparse-{size.lower()})
"""


def dataset_card():
    langs = "hi, mr, bn, gu, ta, te, kn, pa, ml, en"
    return f"""---
license: cc-by-4.0
language: [hi, en, mr, bn, gu, ta, te, kn, pa, ml]
task_categories: [text-generation]
tags: [structured-extraction, json, hinglish, indic, kirana, retail, order-parsing, synthetic, adaption]
size_categories: [10K<n<100K]
configs:
  - config_name: default
    data_files:
      - {{split: train, path: train.jsonl}}
      - {{split: validation, path: validation.jsonl}}
  - config_name: localized_verified
    data_files: [{{split: train, path: localized_verified.jsonl}}]
  - config_name: test
    data_files:
      - {{split: test_set_1, path: test_set_1.jsonl}}
      - {{split: test_set_2_blind, path: test_set_2_blind.jsonl}}
---

# VyaparParse kirana orders

WhatsApp-style Indian grocery (kirana) orders paired with a strict JSON order, in Hinglish/Romanised Hindi and **10 Indian locales**
({langs}). Built for the *Adaptive Intelligence Challenge* (Adaption × HackCulture) to train
[VyaparParse-2B](https://huggingface.co/{HF_USER}/VyaparParse-2B) and [VyaparParse-4B](https://huggingface.co/{HF_USER}/VyaparParse-4B).

| Split | Rows | What it is |
|---|---|---|
| `train` | 24,500 | 60% synthetic Hinglish (labels correct by construction) + 40% Adaption-localized, verified |
| `validation` | 500 | held out from the same mix |
| `localized_verified` | 18,737 | every Adaption-localized row that passed the number-preservation check |
| `test_set_1` | 101 | hand-written; frozen before any training data existed |
| `test_set_2_blind` | 102 | hand-written; frozen (sha256-pinned) before the v2 data rules were written |

Each row: `message` (customer text), `order` (gold JSON), `language`, `source`. Test rows also carry `category`
(alias, units, numerals, distractor, null_trap, cues, boundary, modify, not_order, script, unmatched, messy, basic).
`order_schema.json`, `catalog.json` (44 SKUs + units), and `system_prompt.txt` define the task.

## How it was built

1. **Correct by construction.** A generator samples the gold order first (SKUs, quantities, action, delivery, timing, payment, name, out-of-catalog items),
   then renders a messy message from it using alias tables (Hinglish, Devanagari, regional, brand names such as *surf*, *colgate*, *vim bar*),
   quantity phrasings (*paav*, *dedh*, *dhai*, *darjan*, *tray*, pack × size, gram/ml), regional number words, distractors (phone/flat numbers, past orders, prices),
   self-corrections, and delivery/payment cues.
2. **Localized with Adaption.** 10,000 orders were localized into 10 locales (≈50k rows). Adaption's own completions were discarded,
   and our exact gold label was re-attached through the source row's id.
3. **Verified.** A localized row is kept only if every number survives translation (Unicode-normalised Indic digits) and the source
   expressed no quantity in words. 2,013 of 49,600 translations (4%) changed a number and were dropped, e.g. "quarter kilo" → "पौने दो किलो", "1 dozen" → Bengali "1 hali" (= 4).
4. **Leak control.** Any generated row with more than 90% string similarity to either test set is dropped.

## Limitations

Synthetic and machine-translated; not real customer data. Phone numbers in messages are fixed dummy numbers (9876543210, 9822012345), not real subscribers. The fixed 44-item catalog does not cover every kirana product. Translations that kept
every number can still lose a non-numeric cue (e.g. a delivery request).
"""


def main():
    for size in ["2B", "4B"]:
        d = ROOT / f"release/model_{size.lower()}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "README.md").write_text(model_card(size))
        (d / "vyaparparse_prompt.py").write_text(PROMPT_HELPER)
    (ROOT / "release/dataset/README.md").write_text(dataset_card())
    shutil.copy(ROOT / "eval/FROZEN.md", ROOT / "release/dataset/FROZEN.md")
    print("cards written")


if __name__ == "__main__":
    main()
