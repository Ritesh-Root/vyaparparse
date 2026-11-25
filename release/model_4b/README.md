---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
language: [hi, en, mr, bn, gu, ta, te, kn, pa, ml]
pipeline_tag: text-generation
library_name: transformers
datasets: [Ritesist/vyaparparse-kirana-orders]
tags: [structured-extraction, json, hinglish, indic, kirana, retail, order-parsing, adaption, autoscientist, lora-merged]
---

# VyaparParse-4B

**Turns Indian kirana (grocery) WhatsApp orders, written in Hinglish, Hindi, or 9 other Indian languages, into a strict JSON order.**
Fine-tuned from [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) with [Adaption](https://adaptionlabs.ai) AutoScientist for the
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
| Qwen3.5-2B (untrained) | 13.9% | 9.8% | 0.582 | 42.6% | 91.2% |
| Qwen3.5-4B (untrained) | 68.3% | 58.8% | 0.793 | 96.1% | 99.0% |
| **VyaparParse-2B** | 90.1% | 91.2% | 0.949 | 99.7% | 99.0% |
| **VyaparParse-4B** | 98.0% | 93.1% | 0.975 | 100.0% | 100.0% |

<details><summary>Per-category exact match for VyaparParse-4B</summary>

| Category | Test Set 1 | Test Set 2 |
|---|---|---|
| alias | 100.0% | 100.0% |
| basic | 100.0% | 100.0% |
| boundary | – | 85.7% |
| cues | – | 90.0% |
| distractor | 92.3% | 87.5% |
| messy | 85.7% | 100.0% |
| modify | 100.0% | 100.0% |
| not_order | 100.0% | 100.0% |
| null_trap | 100.0% | 100.0% |
| numerals | – | 80.0% |
| script | 100.0% | 85.7% |
| units | 100.0% | 90.9% |
| unmatched | 100.0% | 100.0% |

</details>

## Usage

The model expects the frozen task prompt (catalog + rules) in a single user turn. `vyaparparse_prompt.py` in this repo builds it.

```python
# pip install -U "transformers>=4.57" accelerate
import json, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vyaparparse_prompt import build_prompt   # ships in this repo

repo = "Ritesist/VyaparParse-4B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

msg = "bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"
chat = [{"role": "user", "content": build_prompt(msg)}]
inputs = tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False,
                                 return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
print(json.loads(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)))
# {"action": "new_order", "items": [{"sku": "atta", "qty": 2.5}, {"sku": "jeera", "qty": 0.25}, {"sku": "coriander", "qty": null}],
#  "unmatched": [], "customer_name": null, "fulfilment": "home", "when": null, "payment": "udhaar"}
```

Output keys: `action` (new_order · add_items · remove_items · update_items · cancel_order · not_an_order), `items` [{sku, qty}],
`unmatched`, `customer_name`, `fulfilment` (home · pickup), `when` (asap · today · tomorrow), `payment` (cash · upi · udhaar).
Quantities are in each SKU's catalog unit (kg, l, pcs, packet, bunch). The schema is `order_schema.json` in the dataset repo.

## Training

- **Data**: 24,500 rows from [Ritesist/vyaparparse-kirana-orders](https://huggingface.co/datasets/Ritesist/vyaparparse-kirana-orders): 60% synthetic Hinglish/Romanised orders
  whose labels are correct by construction (the gold JSON is sampled first, then the message is rendered from it), and 40% the same kind of orders
  **localized by Adaption into 10 Indian locales** (hi, mr, bn, gu, ta, te, kn, pa, ml, en-IN). Every localized row passed an automatic
  number-preservation check. Of 49,600 translations, 2,013 (4%) silently changed a quantity and were discarded.
- **Recipe**: Adaption AutoScientist, 3 iterations, best iteration LoRA r=64, alpha=128,
  1 epoch(s), lr 5e-05, cosine schedule, loss on completions only; AutoScientist win rate vs. base 77.0%.
  The LoRA was merged into the base weights for this release.

## Limitations

- Fixed 44-SKU catalog. Products outside it go to `unmatched`; for a different catalog, re-train with the generator.
- Weakest areas: number words in less-common languages, long rambling messages with several distractors, and native-script messages from
  languages with few training rows. Check quantities before charging customers.
- Synthetic plus machine-translated training data. It has not been validated on real shop chat logs.
- Not for financial, legal, or medical decisions.

## Citation / links

Dataset: [Ritesist/vyaparparse-kirana-orders](https://huggingface.co/datasets/Ritesist/vyaparparse-kirana-orders) · Kaggle: [ritesh2006/vyaparparse-4b](https://www.kaggle.com/models/ritesh2006/vyaparparse-4b)
