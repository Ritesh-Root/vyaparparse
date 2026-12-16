# Adaption Visualize

The local training CSV contains **37,748** data rows. Visualize reported **5,000** rows in the language coverage answer. The reported total is **32,748 rows short** of the CSV total.

Adaption used `vyaparparse-v31-train-visualize.csv` and `vyaparparse-eval-exact-match.csv` as dataset labels. The import offered no naming field and the dataset views exposed no rename control. The app’s authentication route briefly redirected through Google and returned to Adaption automatically without account selection or credential entry. No input/output column picker or credit-spend prompt appeared. The first file selection pointed to a JPEG and the import form rejected it by type. The verified training CSV was selected on retry.

## `00_dataset_overview.png`

**Question**

None. This is the dataset overview.

**Visualize answer**

None.

**Reported rows**

The Dataset View did not display a row count. The local training CSV contains 37,748 data rows. Visualize reported 5,000 for the language coverage chart.

**Result**

Saved. Dataset View showed the imported filename and all eight columns. This view displayed no row count. The separate Measure view displayed a processing message.

## `01_language_coverage.png`

**Question**

Show a horizontal bar chart of the number of rows for each value of the `language` column, sorted from most to fewest rows. Put the count on each bar and give the total number of distinct languages in the title.

**Visualize answer**

>Hinglish / Romanised Hindi accounts for 3,916 of 5,000 rows—about 78% of the dataset—and is overwhelmingly more common than any of the other 19 languages. The remaining languages are tightly clustered at 71 rows or fewer, ranging from Nepali at 71 to Kashmiri at 42.

**Reported rows**

5,000

**Result**

Saved

**Export**

Visualize offered “Download chart as image.” The browser download destination could not be verified for the required output folder, so no separate export was saved.

## `02_script_by_language.png`

**Question**

For each `language`, show a 100% stacked horizontal bar chart of the share of rows in each `script` value. Sort languages the same way as the previous chart.

**Visualize answer**

>Hinglish / Romanised Hindi is almost evenly divided between mixed Devanagari–Latin script (52.9%) and Latin script (47.0%). In contrast, 18 of the other 19 languages have at least 85% of their rows in a single dominant script; Kashmiri is the exception, with 78.6% in Perso-Arabic and most of the remainder in Devanagari. This covers 20 languages from a dataset of 5,000 rows.

**Reported rows**

5,000

**Result**

Saved. The chart reverses the previous chart’s tie order for Malayalam/Marathi and Hindi/Urdu.

**Export**

Visualize offered “Download chart as image.” The browser download destination could not be verified for the required output folder, so no separate export was saved.

## `03_action_mix.png`

**Question**

Show a bar chart of the number of rows for each `action` value, with the percentage of all rows on each bar.

**Visualize answer**

>New orders dominate the 5,000 records, accounting for 3,491 rows (69.8%). Adding items is a distant second at 704 rows (14.1%), while cancellations are rare at just 19 rows (0.4%); the other three actions together make up the remaining 15.7%.

**Reported rows**

5,000

**Result**

Saved. The chart uses row-count bars and percentage labels.

**Export**

Visualize offered “Download chart as image.” The browser download destination could not be verified for the required output folder, so no separate export was saved.

## `04_cue_coverage_by_language.png`

**Question**

For each `language`, what percentage of rows have `has_cue` equal to `yes`? Show a bar chart sorted from highest to lowest percentage, with the percentage on each bar.

**Visualize answer**

>Punjabi has the highest cue-positive rate at 50.7% (34 of 67 rows), while Kashmiri has the lowest at 16.7% (7 of 42).
> 
> - Across all 5,000 rows, 1,864—or 37.3%—are cue-positive.
> - As the earlier language breakdown showed, Hinglish / Romanised Hindi dominates the dataset. Its 37.9% rate therefore heavily shapes the overall figure, while each other language is represented by only 42–71 rows.

**Reported rows**

5,000

**Result**

Saved. The horizontal bars are sorted by cue-positive percentage and labeled with percentages.

**Export**

Visualize offered “Download chart as image.” The browser download destination could not be verified for the required output folder, so no separate export was saved.

## `05_source_by_language.png`

**Question**

For each `language`, show a stacked horizontal bar chart of row counts split by `source` (`generator` vs `adaption-localized-verified`). Add the overall total for each source in the title.

**Visualize answer**

>The sources do not overlap by language: all 3,916 Hinglish / Romanised Hindi rows come from the generator, while all 1,084 rows across the other 19 languages come from the localized, verified adaptation source. This split covers the full dataset of 5,000 rows.

**Reported rows**

5,000

**Result**

Saved. The two source totals appear in the legend and answer. The chart title omits those totals.

**Export**

Visualize offered “Download chart as image.” The browser download destination could not be verified for the required output folder, so no separate export was saved.

## `06_base_vs_finetuned.png`

**Question**

Show a grouped bar chart of `exact_match_pct` by `model`, with one bar for each `test_set` and the value on each bar. Keep the rows in file order.

**Visualize answer**

>VyaparParse-4B v2 leads the comparison, reaching 98.0% exact match on Test Set 1 and 93.1% on Test Set 2.
> 
> - Results are broadly consistent across the two test sets: each model’s scores differ by no more than 9.5 percentage points. VyaparParse-2B v2 is the only model that scores slightly higher on Test Set 2.
> - VyaparParse-2B v2 and qwen3.5-397b form a close group around 90% on both test sets, while the two untrained models trail—especially Qwen3.5-2B, at 13.9% and 9.8%.
> 
> These comparisons cover 10 results across five models and two test sets.

**Reported rows**

10 results across five models and two test sets, matching the 10 data rows in the local evaluation CSV.

**Result**

Saved. Visualize drew the requested groups and test-set series. The chart omitted numeric labels on the bars and changed the model order. The CSV order is Qwen3.5-2B (untrained), VyaparParse-2B v2, Qwen3.5-4B (untrained), VyaparParse-4B v2, qwen3.5-397b. The chart order is Qwen3.5-4B (untrained), Qwen3.5-2B (untrained), qwen3.5-397b, VyaparParse-2B v2, VyaparParse-4B v2.

**Export**

Visualize offered “Download chart as image.” The browser download destination could not be verified for the required output folder, so no separate export was saved.
