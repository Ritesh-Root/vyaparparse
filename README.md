# VyaparParse

**A small open model that turns Indian kirana (grocery) WhatsApp orders into strict JSON, in Hinglish and Indian languages, running on your own hardware.**

```text
bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena
```

becomes

```json
{
  "action": "new_order",
  "items": [
    {"sku": "atta", "qty": 2.5},
    {"sku": "jeera", "qty": 0.25},
    {"sku": "coriander", "qty": null}
  ],
  "unmatched": [],
  "customer_name": null,
  "fulfilment": "home",
  "when": null,
  "payment": "udhaar"
}
```

2.5 kg atta, 250 g jeera, coriander with no stated quantity ("10 rupay ka" is a price, not a quantity), home delivery, on credit. Both released models return exactly this JSON for this message.

Built for the **Adaptive Intelligence Challenge** (Adaption x HackCulture). Models: VyaparParse-2B and VyaparParse-4B, fine-tuned from Qwen3.5-2B and Qwen3.5-4B with Adaption AutoScientist.

### Judging criteria at a glance

| Criterion | Where to look |
|---|---|
| Measurable improvement over baseline | [Results](#results): 2B 13.9% -> 90.1% (Test Set 1) and 9.8% -> 91.2% (Test Set 2); 4B 68.3% -> 98.0% and 58.8% -> 93.1%, exact match against the same-size untrained base |
| Quality and originality of the adapted dataset | [How the data was built](#how-the-data-was-built): labels correct by construction, Adaption localize/translate with our gold labels re-attached, number-preservation check, calibrated semantic judge, leak control |
| Real-world applicability and impact | [Why it matters](#why-it-matters), [Limitations](#limitations) |
| Use of Adaptive Data, AutoScientist and Visualize | [How Adaption was used](#how-adaption-was-used): full credit ledger, including the two features we measured and rejected |
| Open release quality | [Models and data](#models-and-data), [Reproduce](#reproduce), model and dataset cards in `release/` |

---

## Why it matters

Kirana shops across India take orders on WhatsApp. The messages are short, informal, and mixed: Hinglish in Roman script, Devanagari, regional languages, typos, voice-note style rambling.

Reading them correctly needs local knowledge that general models often miss:

- **Quantity words:** *paav* = 0.25, *sawa* = 1.25, *dedh* = 1.5, *paune do* = 1.75, *dhai* = 2.5, *darjan* = 12.
- **Regional number words:** *rendu*, *duto*, *don*, *be*.
- **Money is not quantity:** "10 rupay ka dhaniya" means qty `null`, never a guess.
- **"do" is ambiguous:** 2 in "do kilo", but "give" in "bhej do".
- **Distractors:** phone numbers, flat numbers, old bills, prices, self-corrections ("10... nahi nahi 12").
- **Intent:** new order vs. add, remove, update, cancel, or not an order at all (a question, a complaint, a payment confirmation).
- **Cues:** delivery vs. pickup, today vs. tomorrow, cash vs. UPI vs. *udhaar* (credit).

A shop owner needs the order right, not just valid-looking JSON. The untrained Qwen3.5-2B produced schema-valid JSON 92.1% of the time on Test Set 1, but the whole order was correct only 13.9% of the time.

**Why a small owned model.** Large hosted models already do this task well (see Results). VyaparParse shows that a 2B model (phone-class size) and a 4B model (single small GPU or server) can reach similar accuracy on this task, run offline, keep customer messages on the device, and pay no per-message API fee. We have not measured latency or memory on a real phone yet.

**Languages.** The released v2 models are trained on Hinglish/Romanised Hindi plus 10 Indian locales (hi, mr, bn, gu, ta, te, kn, pa, ml, en-IN). The v3 experiment extends training to 19 languages by adding Konkani, Maithili, Odia, Assamese, Urdu, Bhojpuri, Nepali, Sindhi and Kashmiri; see [v3: 19 languages](#v3-19-languages).

---

## Results

All numbers below come from `eval/runs/cloud_keep/*.score.json` (our models and untrained bases) and `eval/runs/hosted/*.score.json` (hosted models). Every model gets the same frozen prompt (`vyapar/spec.py`). Our models and the untrained bases run with greedy decoding on a Kaggle T4 GPU. Hosted models run at temperature 0 through the Adaption Responses API.

**Exact match (EM)** means the whole JSON order is correct: every item and quantity, the action, unmatched products, name, fulfilment, timing and payment. The scorer (`eval/score.py`) reads the first JSON object in the output, so EM does not require schema-valid output; schema validity is reported separately. Customer names and out-of-catalog product names are compared case-insensitively, with honorifics such as *ji* removed and a 0.8 string-similarity threshold.

### Headline: exact match

| Model | How it runs | Test Set 1 EM (101 cases) | Test Set 2 EM (102 cases, blind examples) |
|---|---|---|---|
| Qwen3.5-2B, untrained | own weights, offline | 13.9% | 9.8% |
| Qwen3.5-4B, untrained | own weights, offline | 68.3% | 58.8% |
| VyaparParse-2B v1 | own weights, offline | 88.1% | 80.4% |
| **VyaparParse-2B v2** (released) | own weights, offline | **90.1%** | **91.2%** |
| **VyaparParse-4B v2** (released) | own weights, offline | **98.0%** | **93.1%** |
| qwen3.5-397b | hosted API | 91.1% | 90.2% |
| deepseek-v4-flash | hosted API | 97.0% | not run (model withdrawn) |

**Improvement over the same-size untrained base:**

| Model | Test Set 1 | Test Set 2 |
|---|---|---|
| 2B v2 | 13.9% -> 90.1% (+76.2 points) | 9.8% -> 91.2% (+81.4 points) |
| 4B v2 | 68.3% -> 98.0% (+29.7 points) | 58.8% -> 93.1% (+34.3 points) |

**How to read this.**

- VyaparParse does not beat frontier models in general. deepseek-v4-flash scores 97.0% on Test Set 1, above VyaparParse-2B (90.1%) and one case below VyaparParse-4B (98.0%). We could not score it on Test Set 2: by the time we ran that set (17 Dec 2026), the Adaption API returned "Model not found" for deepseek-v4-flash.
- The claim is narrower: a small model you own reaches frontier-level accuracy on this one task, offline, with no per-message API cost.
- On Test Set 2 the 2B model (91.2%) is level with qwen3.5-397b (90.2%), a hosted model far larger than it. The two are one case apart. Some of qwen3.5-397b's misses are output-format failures rather than misreadings: only 93.1% (Test Set 1) and 92.2% (Test Set 2) of its outputs were schema-valid.
- With 101 and 102 cases, one case is about 1 point. Treat gaps of one or two cases as ties.
- VyaparParse-2B v1 was trained with an earlier version of the prompt (before the v2 rules were added) and is scored with the current one.

### All metrics

- **Item F1:** F1 over (sku, qty) pairs.
- **Null accuracy:** of all the places where the gold answer is `null` (a missing quantity, no delivery cue, and so on), the share where the model also said `null` instead of guessing.
- **Schema-valid:** the output passes the JSON schema.
- **API cost:** the hosted cost of one pass over the test set, as reported by the Adaption Responses API.

**Test Set 1 (101 cases)**

| Model | EM | Item F1 | Null accuracy | Schema-valid | API cost |
|---|---|---|---|---|---|
| Qwen3.5-2B, untrained | 13.9% | 0.621 | 45.7% | 92.1% | none |
| Qwen3.5-4B, untrained | 68.3% | 0.871 | 95.5% | 99.0% | none |
| VyaparParse-2B v1 | 88.1% | 0.956 | 99.5% | 100.0% | none |
| VyaparParse-2B v2 | 90.1% | 0.962 | 99.5% | 100.0% | none |
| VyaparParse-4B v2 | 98.0% | 1.000 | 100.0% | 100.0% | none |
| qwen3.5-397b (hosted) | 91.1% | 0.961 | 99.7% | 93.1% | $0.651 |
| deepseek-v4-flash (hosted) | 97.0% | 1.000 | 99.5% | 100.0% | $0.005 |

**Test Set 2 (102 cases; blind examples, pre-declared categories)**

| Model | EM | Item F1 | Null accuracy | Schema-valid | API cost |
|---|---|---|---|---|---|
| Qwen3.5-2B, untrained | 9.8% | 0.582 | 42.6% | 91.2% | none |
| Qwen3.5-4B, untrained | 58.8% | 0.793 | 96.1% | 99.0% | none |
| VyaparParse-2B v1 | 80.4% | 0.895 | 99.2% | 100.0% | none |
| VyaparParse-2B v2 | 91.2% | 0.949 | 99.7% | 99.0% | none |
| VyaparParse-4B v2 | 93.1% | 0.975 | 100.0% | 100.0% | none |
| qwen3.5-397b (hosted) | 90.2% | 0.962 | 99.5% | 92.2% | $0.662 |

"none" means there is no per-message API fee. You still pay for your own hardware.

<details>
<summary>Test Set 2 exact match by category</summary>

Some categories have only 4 to 8 cases, so one case moves the score by 12.5 to 25 points.

| Category (cases) | What it tests | 2B untrained | 4B untrained | 2B v1 | 2B v2 | 4B v2 |
|---|---|---|---|---|---|---|
| basic (8) | clear, simple orders | 12% | 100% | 100% | 100% | 100% |
| alias (12) | Hindi, regional and brand product names | 0% | 50% | 100% | 92% | 100% |
| units (11) | fractions, grams/ml, dozens, conversions | 0% | 45% | 73% | 91% | 91% |
| numerals (10) | number words across languages | 0% | 20% | 50% | 80% | 80% |
| boundary (7) | in-message correction vs. change to an earlier order | 0% | 100% | 86% | 100% | 86% |
| distractor (8) | phone/flat numbers, prices, past orders | 0% | 62% | 88% | 88% | 88% |
| null_trap (7) | missing quantity or field; must not guess | 0% | 86% | 86% | 100% | 100% |
| cues (10) | implied delivery, pickup, payment, timing | 0% | 30% | 50% | 90% | 90% |
| not_order (7) | questions, complaints, payment confirmations | 86% | 86% | 100% | 100% | 100% |
| modify (6) | add, remove, update, cancel | 17% | 83% | 100% | 100% | 100% |
| script (7) | Devanagari, mixed script, other languages | 14% | 71% | 86% | 86% | 86% |
| unmatched (4) | products outside the catalog | 0% | 0% | 50% | 75% | 100% |
| messy (5) | long, typo-heavy, many fields at once | 20% | 40% | 80% | 80% | 100% |

</details>

### v3: 19 languages

v3 trains on 19 languages: v2's 10 locales plus Konkani, Maithili, Odia, Assamese, Urdu, Bhojpuri, Nepali, Sindhi and Kashmiri. Every multilingual training row passed the number check and the judge. The hand-written test sets are mostly Hinglish and English, so v3 is also scored on the 707-row multilingual silver set (see [About the test sets](#about-the-test-sets)). v3 is an experiment; the released models are v2. Score files: `eval/runs/cloud_v3/` (Test Sets 1 and 2) and `eval/runs/silver707/` (silver).

| Model | Test Set 1 EM | Test Set 2 EM | Silver EM (707 rows, 19 languages) |
|---|---|---|---|
| VyaparParse-2B v2 (released) | 90.1% | 91.2% | 78.4% |
| VyaparParse-2B v3 | 80.2% | 82.4% | 87.3% |
| VyaparParse-4B v3 | 85.1% | 85.3% | 94.6% |

v3 raised the 2B model's silver EM from 78.4% to 87.3%, but lost 9 to 10 points on both hand-written sets. Most of that loss comes from `not_order`: both v3 models scored 0% there on both test sets, where v2 scored 100%. `modify`, which includes cancels, also dropped (Test Set 2: 100% to 83%). The cause was a bug in our split builder. To keep silver orders out of training, `data/build_v3.py` removed every training row whose gold JSON matched a silver row's gold. A bare non-order or cancel has the same gold JSON for every message (no items, no cues), so this removed every `not_an_order` and `cancel_order` row from v3's training set.

v3.1 fixes the builder. Orders with no items and no cues are never held out by gold; golds are compared in canonical form; and the build now fails if any of the six actions is missing. v3.1 trains on 37,748 rows (3,168 `not_an_order`, 144 `cancel_order`) with zero gold or text overlap with the silver set. The v3.1 runs are training on AutoScientist now (`train/v31_pipeline.sh`).

### About the test sets

Both test sets are hand-written and frozen. Their sha256 hashes are in [`eval/FROZEN.md`](eval/FROZEN.md):

| File | Cases | Frozen | sha256 |
|---|---|---|---|
| `eval/testset.jsonl` (Test Set 1) | 101 | 2026-11-25, before any training data existed | `28735972865afa36cb6c2c1ca955359cdfa3c2239c9cdc21324812ab9697c4ab` |
| `eval/testset_v2.jsonl` (Test Set 2) | 102 | 2026-11-25, after v1 results, before the v2 generator rules were written | `b5fd78263964b83b61470279be28207c323cd9900c1ec9723be0e82aa0518c23` |

Check them with `shasum -a 256 eval/testset*.jsonl`.

No test case is used as training data, and the generator drops near-copies of test messages (see Leak control). The tests did shape the work, though. The v2 prompt rules and generator rules were written after we had seen v1's results on Test Set 1, so Test Set 1 is not blind for v2 and later models. Test Set 2's examples were locked before those rules existed. The same person wrote both test sets and the generator, and the Test Set 2 categories were known when the v2 rules were written. Read Test Set 2 as **blind examples with pre-declared categories**, not as a fully independent benchmark.

The **multilingual silver set** (`eval/testset_silver.jsonl`, built by `data/build_v3.py`) holds up to 40 rows per language across 19 languages, 707 rows in total. It is machine-translated and verified, not hand-written: every row passed the number check, the first judge, and a second pass by a different judge model (glm-5.3-flash or deepseek-v4-flash, whichever did not judge it first). Its rows are held out by order: any training row, in any language, whose gold order equals a silver row's gold order is removed from training, so no translation of a silver order is trained on. Orders with no items and no cues (a bare non-order or cancel) share one gold JSON across unrelated messages, so they cannot be held out this way; they are excluded from the silver set instead. The judges helped select these rows, so read a hosted judge model's score on the silver set with care.

---

## How the data was built

```text
generator (gold JSON first, then the message)
  -> Adaption localize / translate (19 languages)
  -> our gold label re-attached by source id
  -> number-preservation check
  -> semantic fidelity judge (calibrated)
  -> leak control against both test sets
  -> training mix
```

**1. Correct by construction.** `data/gen_synth.py` samples the gold order first: SKUs, quantities, action, delivery, timing, payment, customer name, out-of-catalog items. It then renders a messy customer message from that order. The renderer uses alias tables (Roman Hinglish, Devanagari, regional names, brands such as *surf*, *colgate*, *vim bar*), quantity phrasings (*paav*, *dedh*, *dhai*, *darjan*, *tray*, pack x size, grams and ml), regional number words, distractors (phone and flat numbers, past orders, prices), self-corrections, and delivery or payment cues. The label is never inferred from the text, so no labelling model can get it wrong. The remaining risk is a bug in the renderer itself, not label noise from a model. Every row is validated against the JSON schema.

**2. Localized and translated with Adaption.** Generated orders were sent to Adaption for localization into 12 Indian locales and translation into 7 more languages. We discard Adaption's completions and re-attach our own gold JSON through the source row's id (`data/join_localized.py`). Adaption changes the message; it never writes the label.

**3. Number-preservation check.** A translated row is kept only if every number in it matches the source, after converting Indic digits (२, ২, ௨ and so on) to ASCII. If the source expressed a quantity in words, the row is skipped, because those numbers cannot be checked this way. A later fix that separates "do" (2) from the verb "do" ("bhej do") raised the verified v2 rows from 18,737 to 21,438. In the first v2 pass, 2,013 of 49,600 translations (4%) silently changed a quantity and were dropped. For example, "quarter kilo" became "पौने दो किलो" (1.75 kg), and a Bengali "1 dozen" became "1 hali" (4). Across the v2 and v3 localize/translate runs, **87,538 translated rows** passed this check (plus 897 from the small v1 batch).

**4. Semantic fidelity judge.** Numbers can survive while a delivery cue, an item or the meaning changes. For v3, every multilingual training row must also pass an LLM judge run through the Adaption Responses API: `glm-5.3-flash` in brief-reasoning mode judged 9,291 rows and `deepseek-v4-flash` judged 2,989 (we split the work because of per-model rate limits). Training rows get one judge pass; silver test rows get a second pass from the other model. The judge is a verifier, never a labeler: it only answers whether the message asks for exactly our gold order. A row is kept only when the judge explicitly returns `faithful: true`.

We calibrated the judge on 300 rows (`data/splits/judge_calibration.jsonl`): 100 good rows, 100 rows with changed numbers, and 100 planted fakes (33 with a changed cue, 27 with a dropped item and 40 with a changed quantity).

| Judge setup | Planted fakes kept out | Good rows kept | Cost for 300 rows |
|---|---|---|---|
| deepseek-v4-flash, one row per call | 99 / 100 | 90 / 100 | $0.0408 |
| **deepseek-v4-flash, batched, 20 rows per call (used for v3)** | **100 / 100** | **98 / 100** | **$0.0144** |
| **glm-5.3-flash, batched, brief reasoning (used for v3)** | **97 / 100** | **99 / 100** | n/a |

The judge does not replace the number check. In one-row-per-call mode it passed 73 of the 100 changed-number rows, so it only ever runs on rows that already passed the deterministic number check. Full numbers: [`eval/judge_calibration_summary.json`](eval/judge_calibration_summary.json).

**5. Leak control.** The generator drops any message with more than 90% string similarity to either test set. Translation sources come only from generator rows, never from test sets. The silver set is held out by gold order across all languages, so the same order cannot appear in training in another language (see About the test sets).

**Training mixes.**

| Version | Rows | Mix |
|---|---|---|
| v1 | 5,597 | generator rows plus a first small localized batch |
| v2 (released) | 24,500 train / 500 val | 60% generator Hinglish (by construction) + 40% Adaption-localized, number-checked rows in 10 locales |
| v3 (experiment) | 36,451 train / 500 val | generator Hinglish + judge-approved rows across 19 languages; a hold-out bug removed every `not_an_order` and `cancel_order` row (see [v3](#v3-19-languages)) |
| v3.1 (experiment) | 37,748 train / 500 val | 29,601 generator Hinglish + 8,147 judge-approved rows across 19 languages; all six actions present (`data/build_v3.py`) |

---

## How Adaption was used

We used Invent a Dataset, localize and translate, Adaptive Data (`prompt_rephrase`), AutoScientist, Visualize, and the Responses API for hosted models. Where a feature did not help this task, we measured it and said no.

**Data: credit ledger.** 1,250 credits were granted; 19.25 were left on 2026-11-29.

| Operation | Rows out | Credits | Outcome | Used? |
|---|---|---|---|---|
| Invent a Dataset pilot | 100 | 10 | Audited: 61/100 schema-valid. Of the 24 schema-valid rows we hand-checked, about 5 had silent label errors. | **No.** Labels never used. |
| Localize 1.5k sources x 9 IN locales (v1) | 2,079 | 21 | 897 kept after the number check | Yes (v1) |
| Localize 10k sources x 10 IN locales (v2) | 49,600 | 496 | 21,438 kept after the number check (with the "do"-verb fix) | Yes (v2 used 10k rows from the 18,737 kept before the fix; v3 pool) |
| Translate 8k digit-only sources x 7 new languages (or, as, ur, bho, ne, sd, ks) | 27,559 | 280 | 26,375 kept | Yes (v3 pool) |
| Localize 8k x IN:kok, IN:mai | 8,078 | 80 | 7,628 kept | Yes (v3 pool) |
| Localize 800 cue-heavy sources x 10 IN locales | 8,000 | 80 | 7,455 kept | Yes (v3 pool) |
| Adaptive Data adapt pilot (`prompt_rephrase`), 500 rows | 500 | 5 | Rephrasings became formal instructions and changed meaning. Platform grade B (7.3/10). | **No.** Rejected for training. |
| Localize 13.7k x 12 IN locales (10% sample) | 16,329 | 165 | 15,297 kept | Yes (v3 pool) |
| Translate 13.7k x 7 new languages (10% sample) | 9,779 | 96 | 9,345 kept | Yes (v3 pool) |
| Responses API: hosted baselines + semantic judge (qwen3.5-397b, deepseek-v4-flash) | n/a | ~2-10 | Baseline scores and judge verdicts | Yes (eval and filtering) |

**Why we rejected two features for this task.**

- **Invent a Dataset** produced fluent rows, but its labels were sometimes wrong in ways only a careful reader would notice. Our labels must be exact, so we kept the generator as the only source of labels.
- **Adaptive Data `prompt_rephrase`** turned casual WhatsApp messages into formal instructions. That is the opposite of the real input, and some rephrasings changed the order itself.

**Localize and translate** did the heavy lifting: 19 languages, with our labels re-attached and every row checked for numbers and, for v3, for meaning.

**AutoScientist trained every model.** For each v2 model it ran 3 iterations and searched its own LoRA recipe. The adapters were then merged into the base weights for release.

| Run | Base | Training rows | Best win rate | Best recipe |
|---|---|---|---|---|
| smoke | Qwen3.5-2B | 1,000 | 0.7598 | n/a |
| v1 | Qwen3.5-2B | 5,597 | 0.9455 | LoRA r=32, 4 epochs, lr 1e-4 |
| **v2 2B** | Qwen/Qwen3.5-2B | 24,500 | **0.9456** | LoRA r=32, alpha=64, dropout 0, 2 epochs, lr 1e-4, cosine, loss on completions only |
| **v2 4B** | Qwen/Qwen3.5-4B | 24,500 | **0.7704** | LoRA r=64, alpha=128, dropout 0.05, 1 epoch, lr 5e-5, weight decay 0.01, cosine, loss on completions only |
| v3 2B | Qwen/Qwen3.5-2B | 36,451 | 0.9784 (1 iteration) | LoRA r=32, alpha=64, dropout 0, 2 epochs, lr 1e-4, cosine, loss on completions only |
| v3 4B | Qwen/Qwen3.5-4B | 36,451 | 0.8634 (3 iterations) | same recipe as v3 2B |

Win rate is AutoScientist's own score for a run (`best_win_rate`), computed by the platform and separate from our test sets. If, as we read it, it compares the tuned model with its base, the 4B win rate is lower because the untrained 4B is already much stronger at this task (68.3% vs. 13.9% on Test Set 1), so there is less room to win. Run ids and full hyperparameters for v2 are in [`train/runs.jsonl`](train/runs.jsonl).

**Visualize** is a web-app feature with no API, so nothing in this repo calls it. `data/make_visualize_csv.py` writes the training set as a flat CSV (`data/splits/v3_visualize.csv`: message, gold order, language, script, item count, action, cue, source) that we load into Visualize to show language, script, action and cue coverage. Visualize describes the data; it did not create or change any label. Screenshots:

Charts made with Adaption Visualize from `data/splits/v3_visualize.csv`, a flat export of the v3.1 training set (37,748 rows). Visualize analysed a 5,000-row sample of the upload, so counts are per 5,000; the shares match the full file (Hinglish is 78% of both). Visualize describes the data; it did not create or edit any label.

- **Languages** ([chart](docs/submission/visualize/01_language_coverage.png)): 20 language labels. Hinglish has 3,916 of 5,000 sampled rows; each of the other 19 languages has 42 to 71.
- **Scripts** ([chart](docs/submission/visualize/02_script_by_language.png)): 18 of the 19 non-Hinglish languages have at least 85% of rows in one native script. Hinglish is 53% mixed Devanagari+Latin, 47% Latin.
- **Actions** ([chart](docs/submission/visualize/03_action_mix.png)): new_order 69.8%, add_items 14.1%, cancel_order 0.4%, the other three 15.7%.
- **Cues** ([chart](docs/submission/visualize/04_cue_coverage_by_language.png)): 37.3% of rows carry a delivery, timing or payment cue; every language has some (Kashmiri lowest at 16.7%, Punjabi highest at 50.7%).
- **Source** ([chart](docs/submission/visualize/05_source_by_language.png)): all Hinglish rows come from our generator; all rows in the other 19 languages are Adaption localize/translate output that passed our checks.
- **Results** ([chart](docs/submission/visualize/06_base_vs_finetuned.png)): exact match by model and test set, from `docs/submission/visualize/eval_exact_match.csv`.
- Dataset overview: [docs/submission/visualize/00_dataset_overview.png.](docs/submission/visualize/00_dataset_overview.png.) Visualize's own text answers, word for word: [docs/submission/visualize/notes.md.](docs/submission/visualize/notes.md.)

![Rows per language (Adaption Visualize)]([chart](docs/submission/visualize/01_language_coverage.png))
![Source by language (Adaption Visualize)]([chart](docs/submission/visualize/05_source_by_language.png))

---

## Models and data

The repos are **private until release**.

| What | Hugging Face | Kaggle |
|---|---|---|
| VyaparParse-2B | [Ritesist/VyaparParse-2B](https://huggingface.co/Ritesist/VyaparParse-2B) | [ritesh2006/vyaparparse-2b](https://www.kaggle.com/models/ritesh2006/vyaparparse-2b) |
| VyaparParse-4B | [Ritesist/VyaparParse-4B](https://huggingface.co/Ritesist/VyaparParse-4B) | [ritesh2006/vyaparparse-4b](https://www.kaggle.com/models/ritesh2006/vyaparparse-4b) |
| Dataset | [Ritesist/vyaparparse-kirana-orders](https://huggingface.co/datasets/Ritesist/vyaparparse-kirana-orders) | [ritesh2006/vyaparparse-kirana-orders](https://www.kaggle.com/datasets/ritesh2006/vyaparparse-kirana-orders) |
| Code | [github.com/Ritesh-Root/vyaparparse](https://github.com/Ritesh-Root/vyaparparse) | |

The model cards are in `release/model_2b/README.md` and `release/model_4b/README.md`. The dataset card is in `release/dataset/README.md`. The dataset release has `train` (24,500), `validation` (500), `localized_verified` (18,737), `test_set_1` (101) and `test_set_2_blind` (102), plus `order_schema.json`, `catalog.json` and `system_prompt.txt`. These are the v2 data.

### Quick start

The model expects the frozen task prompt (catalog plus rules) in one user turn. `build_prompt` lives in `vyapar/spec.py` and ships with each model as `vyaparparse_prompt.py`.

```python
# pip install -U "transformers>=4.57" accelerate
import json, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vyaparparse_prompt import build_prompt   # or: from vyapar.spec import build_prompt

repo = "Ritesist/VyaparParse-2B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

msg = "bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"
chat = [{"role": "user", "content": build_prompt(msg)}]
inputs = tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=False,
                                 return_dict=True, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=300, do_sample=False)
print(json.loads(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)))
```

**Output keys:**

- `action`: one of `new_order`, `add_items`, `remove_items`, `update_items`, `cancel_order`, `not_an_order`
- `items`: a list of `{sku, qty}`, with `qty` in the SKU's catalog unit
- `unmatched`: products outside the catalog
- `customer_name`
- `fulfilment`: `home` or `pickup`
- `when`: `asap`, `today` or `tomorrow`
- `payment`: `cash`, `upi` or `udhaar`

Any field the message does not state is `null`.

---

## Reproduce

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Put your keys in `.env`:

```bash
uv sync
cat > .env <<'EOF'
ADAPTION_API_KEY=...
KAGGLE_API_TOKEN=...   # Kaggle GPU eval and release
HF_TOKEN=...           # Hugging Face release only
EOF
```

Training ran on Adaption AutoScientist (step 7). Every published score for our models and the untrained bases was produced on a Kaggle GPU (step 8), and hosted-model scores come from the Adaption Responses API. The local helpers `eval/run_model.py`, `train/merge_lora.py` and `train/fetch_eval.sh` use MLX and need Apple Silicon. They are optional.

### 0. Check the frozen test sets

```bash
shasum -a 256 eval/testset*.jsonl   # must match eval/FROZEN.md
```

`eval/build_testset.py` and `eval/build_testset_v2.py` hold the hand-written cases. Re-running them rewrites the `.jsonl` files, so check the hashes again afterwards.

### 1. Generate labelled orders (labels correct by construction)

```bash
uv run python data/gen_synth.py --n 20000 --seed 404   # v2 generator rows -> data/synth/synth_404.jsonl
uv run python data/gen_synth.py --n 40000 --seed 505   # v3 -> data/synth/synth_505.jsonl
uv run python data/gen_synth.py --n 40000 --seed 606   # v3 -> data/synth/synth_606.jsonl
```

Rows that are near-duplicates of either test set (more than 90% similar) are dropped and counted in the output.

### 2. Pick translation sources

```bash
uv run python data/make_sources.py data/synth/synth_505.jsonl
# -> data/splits/adapt_src.jsonl (10,000), newlang_src.jsonl (8,000 digit-only), cue_src.jsonl (800 digit-only with a cue)
```

From week 2 on, translation sources are digit-only rows, so the number check stays reliable. The v1 and v2 sources were not filtered this way: their rows with word quantities were dropped after translation, which is most of the gap between 49,600 v2 translations and 21,438 kept. `adapt_src.jsonl` fed the Adaptive Data pilot, not translation.

The source files we actually used are committed in `data/splits/`: `loc_src.jsonl` (v1), `loc_src_v2.jsonl` (v2), `newlang_src.jsonl`, `cue_src.jsonl` and `w2b_src.jsonl` (13.7k, week 2b). `make_sources.py` produces only the week-2 files; `loc_src.jsonl`, `loc_src_v2.jsonl` and `w2b_src.jsonl` were sampled from generator output with one-off commands that are not in the repo, so use the committed files.

### 3. Localize and translate with Adaption, then download

Upload a source file and run Adaption's localize or translate on it. We used the Adaption tools `localize_dataset` and `translate_dataset`. The dataset ids we used are in `data/splits/week2_dataset_ids.json`, `data/splits/week2_runs.json` and `data/splits/w2b_ids.json`. Then download the results:

```bash
mkdir -p data/raw
uv run --env-file .env python data/fetch_many.py w2b_localize12=<dataset_id> w2b_translate7=<dataset_id>
# -> data/raw/<name>.jsonl
# single dataset with a schema audit of its completions: data/fetch_and_audit.py <dataset_id> <name>
```

### 4. Re-attach gold labels and run the number check

```bash
uv run python data/join_localized.py data/raw/w2b_localize12.jsonl data/synth/w2b_localize12_verified.jsonl
# repeat for each raw file; prints kept / rejected counts and the per-language split
```

### 5. Semantic fidelity judge (v3)

Build one judge input from the `*_verified.jsonl` files. For v3 we took an equal-size sample per language (24,700 rows in `data/synth/judge_in_v3.jsonl`, of which 12,280 were judged); that sampling step is a one-off command, not a committed script. Then run:

```bash
uv run --env-file .env python data/judge_batch.py data/synth/judge_in_v3.jsonl data/synth/judged_v3.jsonl \
    --model deepseek-v4-flash --batch 20 --workers 4
```

The run is resumable: rows already in the output file are skipped. `data/judge_rows.py` is the one-row-per-call version. The calibration set is `data/splits/judge_calibration.jsonl` (`truth` and `kind` columns), and its judged outputs are `data/splits/judge_cal.deepseek.jsonl` and `data/splits/judge_cal.batch.jsonl`.

### 6. Build the training split

```bash
# v2: 25,000 rows (15k generator + 10k number-checked localized) -> 24,500 train / 500 val
uv run python data/build_split.py v2 data/synth/v2_mix.jsonl --val 500

# v3: Hinglish + judge-approved multilingual rows, plus the multilingual silver test set
uv run python data/build_v3.py
# -> data/splits/v3_train.jsonl, data/splits/v3_val.jsonl, eval/testset_silver.jsonl
```

`data/synth/v2_mix.jsonl` was assembled with a one-off command that is not in the repo. `data/splits/v2_train.jsonl` and `v2_val.jsonl` are committed, so you can skip straight to training v2.

### 7. Train with AutoScientist

Upload the split as a raw, training-ready dataset:

```bash
uv run --env-file .env python data/upload_raw.py data/splits/v3_train.jsonl   # prints dataset_id
```

Start a run, either with the Adaption MCP tool `create_autoscientist_run` or with the SDK:

```python
# run with: uv run --env-file .env python <script>.py   (needs ADAPTION_API_KEY)
from adaption import Adaption
c = Adaption()
run = c.autoscientist.create(dataset_id="<dataset_id>", model="Qwen/Qwen3.5-2B")   # and Qwen/Qwen3.5-4B
print(run.id)
```

We let AutoScientist choose the hyperparameters (3 iterations). When the runs finish, download the best adapters:

```bash
uv run --env-file .env python train/fetch_adapter.py <run_id>:v3_2b <run_id>:v3_4b
# -> checkpoints/<name>/ (adapter_config.json, adapter_model.safetensors); appends to train/runs.jsonl
```

The v2 run ids are `0615d1f1-f3e2-4957-8497-43aa2c99c3fd` (2B) and `88f5f34b-e6d9-4a25-801f-18738cee21e8` (4B).

### 8. Evaluate on a Kaggle GPU

`cloud/push_eval.sh` packages the test sets, scorer, prompt and adapters as a private Kaggle dataset. It then runs `cloud/kaggle_eval.py` on a Kaggle GPU. The adapter is merged in memory and decoding is greedy. Every job runs on Test Set 1 (`t1`), Test Set 2 (`t2`) and, if `eval/testset_silver.jsonl` exists, the silver set (`t3`).

```bash
cloud/push_eval.sh '[{"name":"v3_2b","base":"Qwen/Qwen3.5-2B","adapter":"adapters/v3_2b"},
                     {"name":"v3_4b","base":"Qwen/Qwen3.5-4B","adapter":"adapters/v3_4b"},
                     {"name":"base_2b","base":"Qwen/Qwen3.5-2B","adapter":null}]' v3_2b v3_4b
cloud/pull_eval.sh   # waits for the kernel, then writes eval/runs/cloud/runs/<name>_<t1|t2|t3>.jsonl + .score.json + summary.json
```

Pass the adapter names (as in `checkpoints/<name>/`) after the jobs JSON. An optional `"bs"` key per job sets the batch size. The runs we report are copied by hand from `eval/runs/cloud/runs/` into `eval/runs/cloud_keep/`.

Hosted baselines use the same prompt at temperature 0. `hosted_eval.py` runs Test Sets 1 and 2 only; it does not yet run the silver set.

```bash
uv run --env-file .env python eval/hosted_eval.py qwen3.5-397b deepseek-v4-flash
# -> eval/runs/hosted/<model>_t1.jsonl / _t2.jsonl + .score.json
```

### 9. Score (no GPU needed)

The scorer is deterministic. You can re-score our committed model outputs to check every number in this README:

```bash
uv run python eval/score.py eval/runs/cloud_keep/v2_2b_t2.jsonl
# prints structure, semantic and per-category metrics; writes eval/runs/cloud_keep/v2_2b_t2.score.json
git diff --stat eval/runs/cloud_keep/   # should show no change
```

The scorer rewrites the `.score.json` next to the input. For hosted runs that drops the `cost_usd` field, so re-score a copy of a hosted file, not the committed one.

### 10. Release (optional)

```bash
uv run python release/build_dataset.py   # -> release/dataset/
uv run python release/make_cards.py      # model cards + dataset card from the score files and train/runs.jsonl
```

`release/build_dataset.py` reads `data/synth/loc404_verified.jsonl`, which steps 3-4 produce; `data/synth/` is not committed.

`cloud/kaggle_release.py` is the Kaggle kernel that merges each LoRA into the base weights, sanity-checks it on GPU, and publishes to Kaggle Models and Hugging Face (private). `release/kaggle_to_hf.sh` is a fallback that copies the merged models from Kaggle Models to Hugging Face.

---

## Repo map

```text
vyapar/spec.py              catalog (44 SKUs), JSON schema, frozen prompt, build_prompt()
data/
  gen_synth.py              generator: gold JSON first, then the message
  make_sources.py           picks digit-only / cue-heavy sources for localize and translate (week 2)
  fetch_many.py             waits for Adaption datasets and downloads them
  fetch_and_audit.py        downloads one Adaption dataset and audits its completions against the schema and test sets
  join_localized.py         re-attaches gold labels by source id; number-preservation check
  judge_rows.py             semantic fidelity judge, one row per call
  judge_batch.py            semantic fidelity judge, 20 rows per call (used for v3)
  build_split.py            training rows with the frozen prompt (v1, v2)
  build_v3.py               v3 mix + leak-free multilingual silver test set
  upload_raw.py             uploads a split to Adaption as a raw dataset
  make_visualize_csv.py     flat CSV of the training set for Adaption Visualize
  splits/                   committed sources, training splits, calibration set, Adaption dataset ids
eval/
  build_testset.py          Test Set 1 (hand-written)
  build_testset_v2.py       Test Set 2 (hand-written; blind examples, pre-declared categories)
  testset.jsonl, testset_v2.jsonl, FROZEN.md
  score.py                  deterministic scorer (exact match, item F1, null accuracy, schema-valid, per category)
  hosted_eval.py            hosted baselines via the Adaption Responses API
  run_model.py              local MLX eval (Apple Silicon, optional)
  judge_calibration_summary.json
  runs/cloud_keep/          model outputs + scores behind every number above
  runs/hosted/              hosted-model outputs + scores
train/
  runs.jsonl                AutoScientist run ids, win rates, best hyperparameters
  fetch_adapter.py          downloads the best adapters from AutoScientist
  fetch_eval.sh, merge_lora.py   local MLX merge + eval (optional)
cloud/
  push_eval.sh, pull_eval.sh, kaggle_eval.py   Kaggle GPU evaluation
  kaggle_release.py         Kaggle kernel: merge LoRA, publish to Kaggle Models + Hugging Face
release/
  build_dataset.py, make_cards.py, kaggle_to_hf.sh
  model_2b/, model_4b/      model cards + vyaparparse_prompt.py
  dataset/                  dataset card, splits, schema, catalog, system prompt
docs/
  submission/facts.json     single source of truth for every number in the submission
  submission/WRITEUP.md     submission write-up
  submission/VISUALIZE_KIT.md   step-by-step guide for the Visualize charts
```

---

## Limitations

- **Fixed catalog.** The catalog has 44 SKUs. Anything else goes to `unmatched`. A different shop catalog needs re-generated data and re-training.
- **Synthetic and machine-translated training data.** The models have not been validated on real shop chat logs.
- **Test sets share an author with the generator.** Both test sets are hand-written and hash-locked, but one person wrote them and the generator. Test Set 2 is blind at the example level, not at the category level. Test Set 1 is not blind for v2 and later, because the v2 rules were written after v1's Test Set 1 results.
- **The silver set is machine-translated.** It measures multilingual consistency, not performance on real native-speaker messages.
- **Weakest areas** (2B v2 on Test Set 2): number words across languages (80%), long messy messages (80%), out-of-catalog products (75%, 4 cases) and native-script messages (86%).
- **The judge is a model.** In calibration it kept out 100/100 planted fakes and kept 98/100 good rows, so a small share of good data is lost and a rare bad row may slip through. It is weak at spotting changed digits, which is why the number check runs first.
- **Language tags come from the translation request.** Some rows tagged with a language usually written in a non-Latin script came back in Latin letters (romanised text, or the source message returned unchanged). `data/build_v3.py` does not filter these yet.
- **Language coverage.** The released v2 models cover Hinglish plus 10 locales. The 19-language coverage applies to v3, whose results are pending.
- **No on-device benchmarks yet.** The 2B size is chosen for phones, but latency and memory on real devices are not reported here.
- **Check before charging.** Confirm quantities before billing a customer. Do not use the models for financial, legal or medical decisions.

---

## License

- **Code:** Apache-2.0
- **Models (VyaparParse-2B, VyaparParse-4B):** Apache-2.0
- **Dataset (vyaparparse-kirana-orders):** CC-BY-4.0
