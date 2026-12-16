---
license: cc-by-4.0
language: [hi, en, mr, bn, gu, ta, te, kn, pa, ml]
task_categories: [text-generation]
tags: [structured-extraction, json, hinglish, indic, kirana, retail, order-parsing, synthetic, adaption]
size_categories: [10K<n<100K]
configs:
  - config_name: default
    data_files:
      - {split: train, path: train.jsonl}
      - {split: validation, path: validation.jsonl}
  - config_name: localized_verified
    data_files: [{split: train, path: localized_verified.jsonl}]
  - config_name: test
    data_files:
      - {split: test_set_1, path: test_set_1.jsonl}
      - {split: test_set_2_blind, path: test_set_2_blind.jsonl}
---

# VyaparParse kirana orders

WhatsApp-style Indian grocery (kirana) orders paired with a strict JSON order, in Hinglish/Romanised Hindi and **10 Indian locales**
(hi, mr, bn, gu, ta, te, kn, pa, ml, en). Built for the *Adaptive Intelligence Challenge* (Adaption × HackCulture) to train
[VyaparParse-2B](https://huggingface.co/Ritesist/VyaparParse-2B) and [VyaparParse-4B](https://huggingface.co/Ritesist/VyaparParse-4B).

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
