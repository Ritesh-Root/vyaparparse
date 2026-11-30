Week 2 of VyaparParse: we stopped trusting translations.

VyaparParse turns WhatsApp orders sent to Indian kirana shops into strict JSON. For the Adaptive Intelligence Challenge (@Adaption Labs × @HackCulture), we used Adaption localization and translation to take our kirana-order data from 10 languages to 19: 18 Indian languages plus Indian English, Bhojpuri to Kashmiri. Our own gold labels were re-attached to every row. Nearly all of our 1,250 Adaption credits went into this step.

Each row must pass two checks:
→ Every number survives the translation.
→ A DeepSeek-V4-Flash judge, run through Adaption's API, confirms it is still the same order. We tested the judge first on a 300-row calibration set with 100 planted label errors (a dropped item, a changed quantity, a changed delivery or payment cue). It kept all 100 out, and kept 98 of 100 good rows.

The judge is weak on translations that changed a number (single-row tests let 73 of 100 through), so the number check runs first.

87,538 translated rows passed the number check. From v3 on, only rows the judge also approves go into training: {{V3_JUDGE_APPROVED_ROWS}} of them.

We also measured Adaptive Data rephrasing on 500 rows, and rejected it for training. Messages turned into formal instructions, and some changed meaning: "dada colgate ko ekta kar do" (brother, make the Colgate just one) became a request for a creative story about Dada and Colgate. Platform grade: B (7.3/10).

Honest comparison, exact match on our frozen, hand-written test sets (Test Set 1, 101 cases / Test Set 2, 102 cases; hashes in eval/FROZEN.md):
• Qwen3.5-397B, hosted: 91.1 / 90.2
• DeepSeek-V4-Flash, hosted: 97.0 / {{HOSTED_DEEPSEEK_T2_EM}}
• VyaparParse-2B (v2): 90.1 / 91.2 (untrained Qwen3.5-2B: 13.9 / 9.8)
• VyaparParse-4B (v2): 98.0 / 93.1 (untrained Qwen3.5-4B: 68.3 / 58.8)

Test Set 2: blind examples in pre-declared categories, locked before the v2 data rules. Same author, so not an independent benchmark.

Adaption's AutoScientist trained both, picking its own LoRA recipe over 3 iterations (win rate vs. base: 94.6% 2B, 77.0% 4B).

We don't beat frontier models in general. We get frontier-level accuracy on this one task from open models you own: offline, no per-message API bill. The phone-size 2B is level with Qwen3.5-397B; the server-size 4B is level with DeepSeek-V4-Flash on Test Set 1.

Next: v3, trained on ~50k rows in Hinglish plus 19 languages (2B: {{V3_2B_T1_EM}} / {{V3_2B_T2_EM}}, 4B: {{V3_4B_T1_EM}} / {{V3_4B_T2_EM}}), then open weights, data and model cards.
The 19-language data in Adaption Visualize: {{VISUALIZE_SCREENSHOTS}}
Hugging Face: huggingface.co/Ritesist (VyaparParse-2B, VyaparParse-4B, vyaparparse-kirana-orders)
Kaggle: kaggle.com/ritesh2006 (vyaparparse-2b, vyaparparse-4b, vyaparparse-kirana-orders)
Code: github.com/Ritesh-Root/vyaparparse

#AdaptiveIntelligenceChallenge #Adaption #HackCulture #IndicNLP #OpenWeights #LLMEvaluation #SmallLanguageModels
