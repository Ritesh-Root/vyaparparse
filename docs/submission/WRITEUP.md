# VyaparParse: final submission

## Idea description (form field, 60 words)

VyaparParse turns messy WhatsApp orders to Indian kirana shops, written in Hinglish and Indian languages, into strict JSON. We generate orders with correct-by-construction labels, localize them with Adaption (10 locales in v2, 19 languages in v3), verify every translated row, and train small owned 2B and 4B models with AutoScientist. Test Set 2 exact match: untrained Qwen3.5-2B 9.8%, VyaparParse-2B 91.2%.

## Links

| What | Repo | URL |
|---|---|---|
| Hugging Face model, 2B | `Ritesist/VyaparParse-2B` | https://huggingface.co/Ritesist/VyaparParse-2B |
| Hugging Face model, 4B | `Ritesist/VyaparParse-4B` | https://huggingface.co/Ritesist/VyaparParse-4B |
| Hugging Face dataset | `Ritesist/vyaparparse-kirana-orders` | https://huggingface.co/datasets/Ritesist/vyaparparse-kirana-orders |
| Kaggle model, 2B | `ritesh2006/vyaparparse-2b` | https://www.kaggle.com/models/ritesh2006/vyaparparse-2b |
| Kaggle model, 4B | `ritesh2006/vyaparparse-4b` | https://www.kaggle.com/models/ritesh2006/vyaparparse-4b |
| Kaggle dataset | `ritesh2006/vyaparparse-kirana-orders` | https://www.kaggle.com/datasets/ritesh2006/vyaparparse-kirana-orders |
| Evaluation code (runs as a Kaggle GPU kernel) | – | https://github.com/Ritesh-Root/vyaparparse/blob/master/cloud/kaggle_eval.py |
| Project repository | `Ritesh-Root/vyaparparse` | https://github.com/Ritesh-Root/vyaparparse |
| Supporting resources | README with full results and reproduce steps; this write-up | https://github.com/Ritesh-Root/vyaparparse#readme · https://github.com/Ritesh-Root/vyaparparse/blob/master/docs/submission/WRITEUP.md |

---

## 1. Measurable performance improvement over baseline

Exact match (EM) means the whole JSON order is right: every item and quantity, plus action, fulfilment, timing, payment, customer name and unmatched items. Names are compared after removing honorifics such as *ji* and *bhaiya*. One wrong field fails the case. Every model gets the same frozen prompt (`vyapar/spec.py`). Our models and the untrained bases run with greedy decoding on Kaggle T4 GPUs (`cloud/kaggle_eval.py`); hosted models run at temperature 0 through the Adaption Responses API (`eval/hosted_eval.py`). The deterministic scorer `eval/score.py` scores all of them. Score files are in `eval/runs/cloud_keep/*.score.json` and `eval/runs/hosted/*.score.json`.

| Model | Test Set 1 EM (101) | Test Set 2 EM (102) | Item F1 (TS2) | Null accuracy (TS2) | Schema-valid (TS2) |
|---|---|---|---|---|---|
| Qwen3.5-2B, untrained | 13.9% | 9.8% | 0.582 | 42.6% | 91.2% |
| VyaparParse-2B v1 | 88.1% | 80.4% | 0.895 | 99.2% | 100.0% |
| **VyaparParse-2B v2** | **90.1%** | **91.2%** | 0.949 | 99.7% | 99.0% |
| Qwen3.5-4B, untrained | 68.3% | 58.8% | 0.793 | 96.1% | 99.0% |
| **VyaparParse-4B v2** | **98.0%** | **93.1%** | 0.975 | 100.0% | 100.0% |

Against its own untrained base, the 2B model gains 76.2 points on Test Set 1 and 81.4 on Test Set 2. The 4B model gains 29.7 and 34.3. With about 100 cases per set, one case is about one point.

Null accuracy matters in a shop. It covers every field the gold order leaves empty (a quantity, delivery, timing, payment or name) and checks that the model also left it empty. The untrained 2B fills most of these with guesses (42.6% null accuracy on Test Set 2); VyaparParse-2B gets 99.7%. For "10 rupay ka dhaniya" the right quantity is `null`: on the 7 `null_trap` cases in Test Set 2, the untrained 2B scores 0% EM and VyaparParse-2B 100%.

**How the test sets were built.** Both sets are hand-written and frozen, with sha256 hashes in `eval/FROZEN.md`. Test Set 1 was frozen before any training data existed. Test Set 2 was frozen after the v1 results but before the v2 generator rules were written. The same author wrote the test sets and the generator, so we call Test Set 2 "blind examples, pre-declared categories", not an independent benchmark. Generators drop any row with more than 90% string similarity to either set. Both sets are mostly Roman-script Hinglish and English with a few Devanagari messages, so they do not measure the other Indian languages. v3 adds a machine-translated silver test set for that: 707 rows, up to 40 per language across 19 languages, held out by gold order so no translation of a test order reaches training. Each silver row passed the number check and two judge passes by different models. Its rows are machine translations, not hand-written cases, so it is a silver set, not a gold one.

**v3: 19 languages (experiment).** v3 adds Konkani, Maithili, Odia, Assamese, Urdu, Bhojpuri, Nepali, Sindhi and Kashmiri to v2's 10 locales. The released models are still v2.

| Model | TS1 EM | TS2 EM | Silver EM (707 rows, 19 languages) |
|---|---|---|---|
| VyaparParse-2B v2 (released) | 90.1% | 91.2% | 78.4% |
| VyaparParse-2B v3 | 80.2% | 82.4% | 87.3% |
| VyaparParse-4B v3 | 85.1% | 85.3% | 94.6% |

v3 raised the 2B silver score by 8.9 points but lost 9 to 10 points on the hand-written sets. Most of the loss is `not_order`, 0% for both v3 models where v2 scored 100%. Our split builder caused it: to hold silver orders out of training it removed every training row whose gold JSON matched a silver gold, and a bare non-order or cancel has the same gold for every message, so all `not_an_order` and `cancel_order` rows left the v3 training set. v3.1 fixes the builder (generic golds are never held out, golds are compared in canonical form, the build fails if an action class is missing) and trains on 37,748 rows with all six actions. The v3.1 runs are training on AutoScientist now.

**Frontier reference.** Hosted frontier models are strong on this task, and we do not claim to beat them in general:

| Hosted model (Adaption Responses API) | TS1 EM | TS2 EM | Schema-valid (TS1) | API cost, TS1 run |
|---|---|---|---|---|
| deepseek-v4-flash | 97.0% | not run (model no longer served by the Adaption API on 17 Dec) | 100.0% | $0.005 |
| qwen3.5-397b | 91.1% | 90.2% | 93.1% | $0.651 |

Our claim is narrower. A phone-size 2B model and a server-size 4B model that the shop owns reach the same accuracy band on this task (90 to 98% EM), run offline, and have no per-message API fee. Gaps of a point or two between models here are one or two cases and are not meaningful.

**Per category, Test Set 2 EM (%).** Categories are small (4 to 12 cases), so one case moves a cell by 8 to 25 points.

| Category (n) | Qwen3.5-2B | v1 2B | v2 2B | v2 4B |
|---|---|---|---|---|
| basic (8) | 12 | 100 | 100 | 100 |
| alias (12) | 0 | 100 | 92 | 100 |
| units (11) | 0 | 73 | 91 | 91 |
| numerals (10) | 0 | 50 | 80 | 80 |
| boundary (7) | 0 | 86 | 100 | 86 |
| distractor (8) | 0 | 88 | 88 | 88 |
| null_trap (7) | 0 | 86 | 100 | 100 |
| cues (10) | 0 | 50 | 90 | 90 |
| not_order (7) | 86 | 100 | 100 | 100 |
| modify (6) | 17 | 100 | 100 | 100 |
| script (7) | 14 | 86 | 86 | 86 |
| unmatched (4) | 0 | 50 | 75 | 100 |
| messy (5) | 20 | 80 | 80 | 100 |

From v1 to v2 the training set grew from 5,597 to 24,500 rows, with new generator rules and many more localized rows. Cues, numerals, unmatched and units improved most; alias dropped by one case (100 to 92).

## 2. Quality and originality of the adapted training dataset

The task, the 44-SKU catalog, the order schema and both test sets are our own.

**Labels are correct by construction.** `data/gen_synth.py` samples the gold JSON first, then renders a customer message from it: Hinglish, Devanagari and brand aliases (*surf*, *colgate*), quantity words (*paav* = 0.25, *sawa* = 1.25, *dedh* = 1.5, *paune do* = 1.75, *dhai* = 2.5, *darjan* = 12), regional number words (*rendu*, *duto*, *don*), phone, flat-number and price distractors, self-corrections ("10... nahi nahi 12"), add/remove/cancel requests, non-orders, out-of-catalog products, and delivery or payment cues. No model ever writes a label.

**Adaption supplies the languages, we keep the labels.** Adaption localize and translate rewrote the messages into 19 languages: 12 locales (hi, mr, bn, gu, ta, te, kn, pa, ml, en, kok, mai) and 7 more languages (or, as, ur, bho, ne, sd, ks). Adaption's completions were discarded. `data/join_localized.py` re-attaches our exact gold label through the source row id.

**Translated rows pass two gates.** The released v2 models used gate 1 only; gate 2 was added for v3.

1. A deterministic number-preservation check (`data/join_localized.py`). Indic digits are Unicode-normalised, and a row is kept only if every number survives and the source used no quantity words.
2. A semantic judge, deepseek-v4-flash, used as a verifier and never as a labeler (`data/judge_batch.py`, 20 rows per call; rubric in `data/judge_rows.py`). It runs only on rows that passed gate 1, and catches a lost delivery cue or a dropped item even when the numbers survive. We calibrated it on 300 rows (`eval/judge_calibration_summary.json`): 100 good rows, 100 translations whose numbers had changed, and 100 planted fakes with a subtly wrong cue, item or quantity. The batched judge used for v3 kept out 100/100 planted fakes and kept 98/100 good rows, for $0.0144 per 300 rows. Only an explicit `faithful: true` is kept. The judge is not a substitute for gate 1: in the single-row calibration it passed 73 of the 100 rows whose numbers had changed.

Across the v2 and later Adaption runs, 87,538 translated rows passed the number check; v3 sent a per-language sample of 24,700 to the judge; 12,280 were judged and 10,937 marked faithful. The released v2 models trained on 24,500 rows: 60% generator Hinglish and 40% localized rows in 10 locales that passed the number check. v3.1 trains on 37,748 rows across all 19 languages: 29,601 generator Hinglish and 8,147 judge-approved translations (`data/build_v3.py`).

## What we rejected and why

What we left out is part of the dataset's quality.

| Rejected | Evidence | Why |
|---|---|---|
| **Invent a Dataset labels** | 100-row pilot: 61/100 schema-valid. About 5 of 24 schema-valid rows we hand-checked had silent label errors. | A wrong label in valid JSON looks right and trains the model to be wrong. Labels never used. |
| **Adaptive Data `prompt_rephrase`** | 500-row pilot, platform grade B (7.3/10). | Casual WhatsApp messages became formal instructions, and some changed meaning. That is the wrong register for real customer text. |
| **Raw translations without verification** | Of 49,600 v2 localizations, 2,013 (4%) silently changed a quantity: "quarter kilo" became "पौने दो किलो" (1.75 kg), and "1 dozen" became Bengali "1 hali" (4). 21,438 rows were kept after a later fix to the `do`-verb rule; the released `localized_verified` split (18,737 rows) is the pool from before that fix, which the v2 models drew from. | About 1 in 25 unchecked rows would teach a wrong number. Numbers can also survive while a cue is lost, which is why we added the judge for v3. |

## 3. Real-world applicability and impact

Kirana shops take orders on WhatsApp in mixed language and script: "bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena". Today the owner reads each message and types it into a ledger. VyaparParse returns an order that a billing or inventory app can validate against the schema and use: `action` (new, add, remove, update, cancel, not an order), `items` with catalog units, `unmatched`, `fulfilment`, `when` and `payment`, including *udhaar* (credit).

A small owned model fits this setting. The 2B model is phone-class in size and needs no network once downloaded, so customer messages can stay on the shop's device, and there is no per-message fee. We have not yet measured latency or memory on a real phone. When the message gives no quantity, delivery, timing or payment, the model leaves that field empty instead of guessing (99.7% null accuracy on Test Set 2).

The model cards state the limits. The catalog is fixed at 44 SKUs; a new catalog means re-running the generator and re-training. The data is synthetic plus machine-translated and has not been validated on real shop chat logs. The hand-written test sets are mostly Hinglish and English, so accuracy in the other languages rests on the silver set. Weak spots are number words in less-common languages and long rambling messages, so quantities should be checked before charging.

## 4. Technical implementation: Adaptive Data, AutoScientist and Visualize

**Adaptive Data platform.** Localize and translate built all the multilingual data, with our gold labels re-attached. We also ran the Adaptive Data adaptation pipeline with the `prompt_rephrase` recipe on 500 rows, measured it (platform grade B, 7.3/10) and rejected it for training, and audited and rejected the labels of a 100-row Invent a Dataset pilot (see "What we rejected"). The Responses API ran the hosted baselines (`eval/hosted_eval.py`) and the judge. We were granted 1,250 credits and had 19.25 left on 2026-11-29.

| Adaption operation | Rows out | Credits | Outcome |
|---|---|---|---|
| Invent pilot | 100 | 10 | audited, labels rejected |
| localize 1.5k × 9 IN locales (v1) | 2,079 | 21 | 897 kept |
| localize 10k × 10 IN locales (v2) | 49,600 | 496 | 21,438 kept |
| translate 8k × 7 new languages | 27,559 | 280 | 26,375 kept |
| localize 8k × kok, mai | 8,078 | 80 | 7,628 kept |
| localize 800 cue-heavy × 10 IN locales | 8,000 | 80 | 7,455 kept |
| `prompt_rephrase` pilot | 500 | 5 | rejected |
| localize 13.7k × 12 IN locales (10% sample) | 16,329 | 165 | 15,297 kept |
| translate 13.7k × 7 new languages (10% sample) | 9,779 | 96 | 9,345 kept |
| Responses API: baselines + judge | – | ~2-10 | baselines + judge |

**AutoScientist** trained every model, LoRA with loss on completions only, with 3 search iterations per v2 run. The v2 run IDs and full hyperparameters are in `train/runs.jsonl`. The Kaggle kernel `cloud/kaggle_release.py` merges each adapter into the base weights for release. Win rate is AutoScientist's own comparison against the base model, separate from our test sets.

| Run | Base | Rows | Best win rate vs base | Best config |
|---|---|---|---|---|
| smoke | Qwen3.5-2B | 1,000 | 76.0% | – |
| v1 | Qwen3.5-2B | 5,597 | 94.6% | r 32, 4 epochs, lr 1e-4 |
| v2 | Qwen3.5-2B | 24,500 | 94.6% | r 32, α 64, 2 epochs, lr 1e-4, cosine |
| v2 | Qwen3.5-4B | 24,500 | 77.0% | r 64, α 128, 1 epoch, lr 5e-5, dropout 0.05 |
| v3 | Qwen3.5-2B / 4B | 36,451 | 97.8% (1 iteration) / 86.3% (3 iterations) | r 32, α 64, 2 epochs, lr 1e-4, cosine |

The 4B win rate is lower likely because its untrained base is already much stronger (68.3% vs 13.9% EM on Test Set 1).

**Visualize** runs in the Adaption web app, not the API, so its evidence is screenshots:

Charts made with Adaption Visualize from `data/splits/v3_visualize.csv`, a flat export of the v3.1 training set (37,748 rows). Visualize analysed a 5,000-row sample of the upload, so counts are per 5,000; the shares match the full file (Hinglish is 78% of both). Visualize describes the data; it did not create or edit any label.

- **Languages** ([chart](visualize/01_language_coverage.png)): 20 language labels. Hinglish has 3,916 of 5,000 sampled rows; each of the other 19 languages has 42 to 71.
- **Scripts** ([chart](visualize/02_script_by_language.png)): 18 of the 19 non-Hinglish languages have at least 85% of rows in one native script. Hinglish is 53% mixed Devanagari+Latin, 47% Latin.
- **Actions** ([chart](visualize/03_action_mix.png)): new_order 69.8%, add_items 14.1%, cancel_order 0.4%, the other three 15.7%.
- **Cues** ([chart](visualize/04_cue_coverage_by_language.png)): 37.3% of rows carry a delivery, timing or payment cue; every language has some (Kashmiri lowest at 16.7%, Punjabi highest at 50.7%).
- **Source** ([chart](visualize/05_source_by_language.png)): all Hinglish rows come from our generator; all rows in the other 19 languages are Adaption localize/translate output that passed our checks.
- **Results** ([chart](visualize/06_base_vs_finetuned.png)): exact match by model and test set, from `docs/submission/visualize/eval_exact_match.csv`.
- Dataset overview: [visualize/00_dataset_overview.png.](visualize/00_dataset_overview.png.) Visualize's own text answers, word for word: [visualize/notes.md.](visualize/notes.md.)

![Rows per language (Adaption Visualize)]([chart](visualize/01_language_coverage.png))
![Source by language (Adaption Visualize)]([chart](visualize/05_source_by_language.png))

## 5. Open release quality

- **Models** on Hugging Face and Kaggle: merged weights, Apache-2.0. The cards (`release/model_2b/README.md`, `release/model_4b/README.md`) carry results, per-category tables, usage code, the training recipe and limitations. `vyaparparse_prompt.py` ships with each model, so the frozen prompt is reproducible.
- **Dataset**, CC-BY-4.0 (`release/dataset/README.md`): `train` 24,500, `validation` 500, `localized_verified` 18,737, `test_set_1` 101, `test_set_2_blind` 102, plus `order_schema.json`, `catalog.json` and `system_prompt.txt`.
- **Reproducibility:** pinned environment (`uv.lock`), seeded generator, deterministic scorer, a Kaggle eval kernel (`cloud/kaggle_eval.py`), and AutoScientist run IDs for v2 (`train/runs.jsonl`). The model cards and dataset card describe the released v2 models.

```bash
shasum -a 256 eval/testset*.jsonl                       # in the GitHub repo; must match eval/FROZEN.md (the HF test splits are reformatted copies)
uv run python data/gen_synth.py --n 20000 --seed 404    # regenerates the generator shard behind v2's Hinglish rows (data/synth/synth_404.jsonl)
uv run python eval/score.py eval/runs/cloud_keep/v2_2b_t2.jsonl   # re-scores VyaparParse-2B on Test Set 2: 91.2% EM
```
