# Visualize evidence kit

The judges score "technical implementation and use of Adaptive Data, AutoScientist and Visualize". The API work is already logged in `docs/submission/facts.json`: AutoScientist trained every model (`autoscientist_runs`), Adaption localize/translate produced the rows in 19 languages, and the Invent pilot and the Adaptive Data `prompt_rephrase` pilot were measured and rejected (`adaption_credit_ledger`). Visualize has no API: someone has to open the Adaption web app, upload a file, ask questions and save the charts. This page walks through that work. It takes about 30–45 minutes.

**What Visualize shows here.** Visualize describes the training data: which languages it covers, how big the orders are, which actions and delivery/payment cues appear, and how many rows came from our generator compared with Adaption localize/translate. It did not create or change any label. Every caption should say this.

**Which judging criterion each chart supports.**

| Criterion | Charts |
|---|---|
| Quality and originality of the adapted training dataset | Q1, Q2, Q6, Q8 |
| Real-world applicability and impact | Q3, Q4, Q5, Q7 |
| Technical implementation; use of Adaptive Data, AutoScientist and Visualize | all charts (Visualize use); Q8 (how localize/translate was used) |
| Measurable improvement over baseline | optional Q9; the Test Set 2 category results quoted under Q5–Q7 |
| Open release quality | section 5 (charts embedded in the write-up, repo README and cards) |

---

## 0. Before you start

1. **Build v3 first.** The charts should describe the v3 training mix (about 50k rows, exact count `{{V3_TRAIN_ROWS}}` from the build output; 19 languages plus Hinglish). v3 is built from the judge output `data/synth/judged_*.jsonl`, so the judge run must be finished first. Then run `uv run python data/build_v3.py`. It prints a line `train ... languages N`: check that N is 19 and that `data/splits/v3_train.jsonl` now exists.
2. **Make the CSV:**

   ```bash
   cd /Users/ritesh/code/vyaparparse
   uv run python data/make_visualize_csv.py
   head -3 data/splits/v3_visualize.csv
   ```

   - If it prints `NOTE: v3_train.jsonl not found, using v2_train.jsonl`, the file describes **v2**, not v3, even though it is still written to `v3_visualize.csv`. Do not present those charts as v3. Either wait for v3 or name every screenshot `v2_...` and say "v2 training set" in the captions. In v2 the Adaption rows passed the number-preservation check only (the DeepSeek judge was added for v3), so a v2 caption must not mention the judge.
   - A `data/splits/v3_visualize.csv` built from v2 is already on disk from an earlier run. Re-run the command after v3 is built and check that the first printed line says `from v3_train.jsonl` before you upload.
   - The script prints a summary: row count, rows per language, rows per source and the 12 most common scripts. Copy that output into `docs/submission/visualize/README.md` (section 5). Captions use these printed numbers. Do not use numbers remembered from elsewhere.
   - **Read the `CHECK:` line.** It lists rows tagged with a language that is normally written in a non-Latin script whose message is written only in Latin letters. In the v3 judge input (`data/synth/judge_in_v3.jsonl`) these are mostly Kashmiri, Bhojpuri, Odia, Nepali and Assamese, plus a few others. Some of these are romanised text. Others are Hinglish source messages that came back from translation unchanged. Chart 2 will show them to judges, so look at a few before you upload. Then either add a filter for them to `data/build_v3.py` (it has none today) and rebuild, or explain them in the chart 2 caption.
3. **File too large?** If the app rejects the upload, make a fixed random sample. Say "random sample of N rows" in every caption.

   ```bash
   uv run python data/make_visualize_csv.py --sample 10000 --seed 0
   ```

4. Create the output folder:

   ```bash
   mkdir -p docs/submission/visualize
   ```

---

## 1. The file: `data/splits/v3_visualize.csv`

The file is UTF-8 with no byte-order mark. It has one row per training example and a header row with these eight columns.

| Column | What it holds | Example values |
|---|---|---|
| `message` | The customer's WhatsApp message, exactly as the model was trained on it | `sir 30 rs ki moong और 5 kg basen ...` |
| `order_json` | The gold order as compact JSON: `action`, `items` [{`sku`, `qty`}], `unmatched`, `customer_name`, `fulfilment`, `when`, `payment` | `{"action":"new_order","items":[{"sku":"moong_dal","qty":null},{"sku":"besan","qty":5},...],"unmatched":[],...}` (the gold for the message above) |
| `language` | Readable language name. Codes such as `hi-Deva-IN` are mapped to names. Generator rows are `Hinglish / Romanised Hindi`. | `Hindi`, `Tamil`, `Urdu`, `English (India)` |
| `script` | Writing system, read from the Unicode blocks of each word in `message`. A message with words in two or more scripts is `Mixed (X+Y)`, naming the two most common with Latin last. A message with no word of two or more letters (only emoji or digits, for example) is `None`. | `Latin`, `Devanagari`, `Perso-Arabic`, `Mixed (Devanagari+Latin)` |
| `n_items` | Number of catalog items in the gold order. It is 0 for `cancel_order` and `not_an_order`, and also for a `new_order` whose products are all outside the catalog (they go in `unmatched`). | `0`, `1`, `5` |
| `action` | Gold action | `new_order`, `add_items`, `remove_items`, `update_items`, `cancel_order`, `not_an_order` |
| `has_cue` | `yes` if the gold order sets any of `fulfilment` (home/pickup), `when` (asap/today/tomorrow) or `payment` (cash/upi/udhaar), otherwise `no` | `yes`, `no` |
| `source` | Where the row came from: `generator` (our rule-based Hinglish generator; the label is set by the same rules that write the message, not by a model) or `adaption-localized-verified` (Adaption localize/translate output with our gold label re-attached, kept only after the number-preservation check; v3 rows were also kept only if the calibrated DeepSeek semantic judge marked them faithful) | `generator`, `adaption-localized-verified` |

Notes:
- The Bengali Unicode block covers both Bengali and Assamese, so `script` reports `Bengali-Assamese` for both. Urdu, Sindhi and Kashmiri all appear as `Perso-Arabic`. Hindi, Marathi, Nepali, Konkani, Maithili and Bhojpuri all appear as `Devanagari`.
- The script derives `language` and `source` from the `lang` field that `data/build_v3.py` writes. v2 rows have no `lang` field. For them the script recovers the language by matching each message against the v2 localize outputs. Any v2 row that does not match counts as `generator`.

---

## 2. Upload

1. Open the Adaption web app (from https://adaptionlabs.ai) and sign in with the hackathon account.
2. Open **Visualize**. If it asks for a dataset, upload `data/splits/v3_visualize.csv` and name it `vyaparparse-v3-train-visualize` (or `vyaparparse-v2-train-visualize` if you used the v2 fallback).
3. The app may ask which columns are the text or the prompt/response. If so, choose `message` as the input or prompt and `order_json` as the output or completion. Leave every other column as a plain field.
4. Wait for processing to finish. Then take **screenshot 00**: the dataset overview with the file name, row count and column list visible.

If a menu has a different name from the ones used here, pick the closest match. The questions below only need the file to be loaded.

---

## 3. The eight questions

Paste each question exactly as written. Each one is phrased to give one clear chart with labelled axes. If Visualize picks a different chart type, add: *"Show it as a bar chart with the count on each bar."*

If Visualize cannot read the JSON in `order_json` (questions 6 and 7), use the fallback wording given under that question. It uses plain text matching.

### Q1. Language coverage
> Show a horizontal bar chart of the number of rows for each value of the `language` column, sorted from most to fewest rows. Put the count on each bar and give the total number of distinct languages in the title.

*Why it helps:* the "quality and originality of the adapted training dataset" criterion. With v3 it shows one chart with 20 values: 19 languages (English (India) is one of them) plus Hinglish. Expect Hinglish to be by far the largest bar, because `data/build_v3.py` takes many more generator rows than rows per language and splits the multilingual rows evenly across the 19 languages. Say this in the caption so the imbalance does not look like an accident.

### Q2. Script by language (native script and code-mixing)
> For each `language`, show a 100% stacked horizontal bar chart of the share of rows in each `script` value. Sort languages the same way as the previous chart.

*Why it helps (dataset quality and originality):* it shows that the data is written in native scripts (Tamil, Gurmukhi, Perso-Arabic and others), not only in romanised text. It also shows the Hinglish rows that mix Devanagari words into Latin text. Read the `CHECK:` line from step 0 before you caption this chart.

### Q3. Items per order
> Show a histogram (one bar per value) of the `n_items` column. Then, for rows where `action` is `new_order` only, tell me what percentage have 3 or more items.

*Why it helps (real-world applicability):* it shows that the data includes long, multi-item orders and not just one-item messages, as real WhatsApp orders often are. The bar at 0 also includes `new_order` rows where every product is outside the catalog (see `n_items`).

### Q4. Action mix
> Show a bar chart of the number of rows for each `action` value, with the percentage of all rows on each bar.

*Why it helps (real-world applicability):* it shows that the data teaches edits (`add_items`, `remove_items`, `update_items`), cancellations and non-orders (`not_an_order`: greetings, complaints, payment confirmations), not only new orders.

### Q5. Cue coverage by language
> For each `language`, what percentage of rows have `has_cue` equal to `yes`? Show a bar chart sorted from highest to lowest percentage, with the percentage on each bar.

*Why it helps (real-world applicability):* delivery, timing and payment cues ("ghar bhej dena", "kal tak", "khate mein likh lo") are what a shopkeeper acts on. Check that every language has a visible share before you write that every language includes them. The 800 cue-heavy sources were localized into 10 Indian locales for exactly this purpose (see `adaption_credit_ledger` in `facts.json`).

*Link to results:* on the `cues` category of Test Set 2 (10 cases; hand-written and frozen, blind examples in pre-declared categories), exact match went from 0% (untrained 2B) and 30% (untrained 4B) to 90% for both v2 models (`facts.json` → `per_bucket_t2`).

### Q6. Units and quantity words
> Using only rows where `language` is `Hinglish / Romanised Hindi` or `English (India)`, count how many rows contain each of these words in `message` (case-insensitive, whole word): kg, kilo, gram, gm, g, litre, liter, ltr, ml, dozen, darjan, packet, pkt, paav, pav, aadha, sawa, dedh, dhai, tray, rs, rupay, rupees. Show a horizontal bar chart of the counts. Then, from `order_json`, tell me what percentage of all items have `"qty": null`.

*Fallback if JSON is not parsed:* replace the last sentence with *"Then count rows whose `order_json` contains the text `"qty":null`."*

*Why it helps (dataset quality and originality):* it shows that the data covers metric units, Indian quantity words (paav = 0.25, aadha = 0.5, sawa = 1.25, dedh = 1.5, dhai = 2.5, dozen = 12), packs and money amounts. The `qty: null` share shows the "never guess a quantity" rule ("10 rupay ka dhaniya" has no quantity). The question uses Romanised rows only, because these words are spelled differently in each script.

*Link to results:* on Test Set 2, the `units` category (11 cases) went from 0% exact match (untrained 2B) to 91% (v2 2B), and `numerals` (10 cases) from 0% to 80% (`facts.json` → `per_bucket_t2`).

### Q7. Unmatched products
> Read `order_json` as JSON. For rows where the `unmatched` list is not empty, list the 20 most common unmatched product names and show them as a horizontal bar chart. Then show, for each `language`, the percentage of rows that have at least one unmatched product.

*Fallback if JSON is not parsed:* *"Count rows where `order_json` does not contain the text `"unmatched":[]`, per `language`, and show 20 example `message` values from those rows."*

*Why it helps (real-world applicability):* real customers ask for things the shop does not stock in its catalog (shampoo, Horlicks, ice cream). The chart shows that the training data teaches the model to report these instead of forcing them onto a wrong SKU.

*Link to results:* the `unmatched` category of Test Set 2 has only 4 cases, so treat it as a sign, not a measurement: 0% exact match for both untrained models, 75% for v2 2B and 100% for v2 4B (`facts.json` → `per_bucket_t2`).

### Q8. Where the rows came from
> For each `language`, show a stacked horizontal bar chart of row counts split by `source` (`generator` vs `adaption-localized-verified`). Add the overall total for each source in the title.

*Why it helps (use of Adaption; dataset quality):* it shows directly how Adaption localize/translate was used. In v3, every non-Hinglish language comes from Adaption output that passed both of our checks (number preservation, then the DeepSeek judge). In the v2 fallback those rows passed the number check only. The Hinglish base comes from our generator.

This chart shows only what went into training. Rows from the Invent pilot (labels audited and rejected) and the Adaptive Data `prompt_rephrase` pilot (rephrasings drifted into formal instructions and changed meaning; platform grade B, 7.3/10) are not in the training set, so they do not appear here. Do not caption this chart as the full record of Adaption use; the credit ledger in `facts.json` is that record.

### Optional Q9. Untrained base vs fine-tuned (measurable improvement)

Visualize can also chart the results. Make a small CSV from `facts.json` (`eval_exact_match_pct`). These are the only rows with final numbers today:

```bash
cat > docs/submission/visualize/eval_exact_match.csv <<'EOF'
model,size,kind,test_set,exact_match_pct
Qwen3.5-2B (untrained),2B,untrained base,Test Set 1,13.9
Qwen3.5-2B (untrained),2B,untrained base,Test Set 2,9.8
VyaparParse-2B v2,2B,fine-tuned with AutoScientist,Test Set 1,90.1
VyaparParse-2B v2,2B,fine-tuned with AutoScientist,Test Set 2,91.2
Qwen3.5-4B (untrained),4B,untrained base,Test Set 1,68.3
Qwen3.5-4B (untrained),4B,untrained base,Test Set 2,58.8
VyaparParse-4B v2,4B,fine-tuned with AutoScientist,Test Set 1,98.0
VyaparParse-4B v2,4B,fine-tuned with AutoScientist,Test Set 2,93.1
qwen3.5-397b,hosted,hosted frontier (API),Test Set 1,91.1
qwen3.5-397b,hosted,hosted frontier (API),Test Set 2,90.2
deepseek-v4-flash,hosted,hosted frontier (API),Test Set 1,97.0
EOF
```

Add the v3 rows ({{V3_2B_T1_EM}}, {{V3_2B_T2_EM}}, {{V3_4B_T1_EM}}, {{V3_4B_T2_EM}}) and the deepseek-v4-flash Test Set 2 row ({{HOSTED_DEEPSEEK_T2_EM}}) only once those scores exist. Never type a guessed number into this file. Upload it as a second dataset named `vyaparparse-eval-exact-match`, then ask:

> Show a grouped bar chart of `exact_match_pct` by `model`, with one bar for each `test_set` and the value on each bar. Keep the rows in file order.

*Why it helps (measurable improvement over baseline):* it puts the gain over the same-size untrained base next to the hosted frontier models. The caption must say that the hosted models score in the same range (deepseek-v4-flash 97.0 on Test Set 1). The claim is that a small open model we own reaches that range offline with no per-message API cost, not that it beats frontier models. Both test sets are hand-written and frozen (101 and 102 cases; sha256 in `eval/FROZEN.md`). Test Set 2 has blind examples in pre-declared categories, written by the same author, so do not call it an independent benchmark.

---

## 4. What to save for each question

Save these for every question (Q1–Q8, and Q9 if you made it) and for the overview (00):

1. **A full-window PNG screenshot** that shows the question you typed and the whole chart, axes and legend included.
2. **The chart's own export**, if Visualize offers one (PNG/SVG image, or the data table as CSV). Save it next to the screenshot with the same number.
3. **Visualize's text answer**, if it gives one (for example "X% of new orders have 3 or more items"). Copy it into the README table in section 5, word for word.

Before you save:
- Hide or crop account details: email address, credit balance, API keys and any other dataset names in the sidebar.
- Check that the chart totals match the script output from step 0 (total rows, number of languages). If they don't, the upload may have been cut short. Re-upload before going further.
- Use the light theme and a window at least 1400 px wide so the labels stay readable.

File names (all in `docs/submission/visualize/`):

| File | Content |
|---|---|
| `00_dataset_overview.png` | Uploaded dataset: name, row count, columns |
| `01_language_coverage.png` (+ `.csv` export) | Q1 |
| `02_script_by_language.png` | Q2 |
| `03_items_per_order.png` | Q3 |
| `04_action_mix.png` | Q4 |
| `05_cue_coverage_by_language.png` | Q5 |
| `06_units_and_quantity_words.png` | Q6 |
| `07a_unmatched_top20.png`, `07b_unmatched_by_language.png` | Q7 (two charts) |
| `08_source_by_language.png` | Q8 |
| `09_base_vs_finetuned.png` (+ `eval_exact_match.csv`) | Q9 (optional) |

If you used the v2 fallback or `--sample`, put that in the file names too (for example `v2_01_language_coverage.png`, `sample10k_01_...`).

---

## 5. Where it goes and how it is cited

1. Put all the files in `docs/submission/visualize/`.
2. Create `docs/submission/visualize/README.md` with:
   - the exact command you ran and its full printed output (step 0);
   - a table with one line per chart: `| file | question (short) | one-line takeaway | judging criterion |`. Use the criterion names from the table at the top of this page. Fill the takeaway with Visualize's own answer, or a number you read off the chart. Use placeholders until then: `{{VIS_N_ROWS}}`, `{{VIS_N_LANGUAGES}}`, `{{VIS_PCT_NEW_ORDER_3PLUS}}`, `{{VIS_PCT_HAS_CUE_MIN_LANG}}`, `{{VIS_PCT_QTY_NULL}}`, `{{VIS_PCT_UNMATCHED}}`, `{{VIS_ROWS_GENERATOR}}`, `{{VIS_ROWS_ADAPTION}}`.
3. Replace `{{VISUALIZE_SCREENSHOTS}}` with a short block that embeds 01, 02, 05 and 08, the four strongest charts, and links to the folder for the rest. The placeholder is in `docs/submission/WRITEUP.md` (3 places), the repo `README.md` and `docs/linkedin_week2.md`. Image paths are relative to each file: `visualize/...` from `docs/submission/WRITEUP.md`, `docs/submission/visualize/...` from the repo `README.md`. For example, in the write-up:

   ```markdown
   ![Rows per language (Adaption Visualize)](visualize/01_language_coverage.png)
   ```

   The model cards (`release/model_2b/README.md`, `release/model_4b/README.md`) and the dataset card (`release/dataset/README.md`) have no placeholder and no Visualize section yet. They are generated by `release/make_cards.py`, so a hand edit to them is lost on the next run. Add the block to the card templates in `release/make_cards.py`, re-run `uv run python release/make_cards.py`, and upload the PNGs with each Hugging Face/Kaggle release (or use absolute GitHub URLs once the repo is public), because relative paths do not resolve there.
4. Commit the PNGs and the README to the repo (https://github.com/Ritesh-Root/vyaparparse). Keep each image under about 1 MB so it loads quickly in the GitHub repo and on Hugging Face/Kaggle. Images in a private repo do not render for judges, so check the links after the repo is made public.

### Caption wording (honest framing)

Use or adapt this wording:

> Charts made with Adaption Visualize from `data/splits/v3_visualize.csv` ({{VIS_N_ROWS}} rows), which is a flat export of the v3 training set. Visualize was used to inspect coverage. It did not create or edit labels. Labels come from our rule-based generator (Hinglish) or are our own gold orders re-attached to Adaption localize/translate output. Those rows were kept only if every number survived (number-preservation check) and a calibrated DeepSeek semantic judge (deepseek-v4-flash, 20 rows per call) marked them faithful (calibration on 300 rows: 100/100 planted fakes kept out, 98/100 good rows kept). These checks lower label noise; they do not prove there is none.

If the charts come from the v2 fallback, use this wording instead:

> Charts made with Adaption Visualize from a flat export of the v2 training set ({{VIS_N_ROWS}} rows). Visualize was used to inspect coverage. It did not create or edit labels. Labels come from our rule-based generator (Hinglish) or are our own gold orders re-attached to Adaption localize output, kept only if every number survived (number-preservation check). The semantic judge was added later, for v3.

Do not write that Visualize found or fixed errors unless it actually did in this session. If the `CHECK:` rows are still in the data, name them in the Q2 caption. Do not hide them.
