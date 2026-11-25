A 2B model wrote valid JSON 92% of the time.
It was right 14% of the time.

That gap is what I've spent this week on, for the Adaptive Intelligence Challenge by Adaption Labs × HackCulture.

Millions of Indian kirana shops take orders on WhatsApp, in messages like:
"bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"

A general model turns that into neat-looking JSON. The shopkeeper needs 2.5 kg flour, 250 g cumin, coriander with no fixed quantity, home delivery, on credit. That means knowing paav = 0.25 and dhai = 2.5, that "10 rupay ka" is a price and not a quantity, and that "do" means 2 in "do kilo" but "give" in "bhej do".

So I built VyaparParse, a small model that reads these orders properly.

How:
→ Hand-wrote a 101-case test set before creating a single training example: Hindi product names, paav/dhai/darjan, phone and flat-number distractors, "nahi nahi 12" self-corrections, Devanagari, Marathi, Bengali, Tamil and Gujarati.
→ Generated training data the other way round: the correct order first, then the messy WhatsApp message, so every label is right by construction.
→ Used Adaption to translate ~60,000 of those orders into 10 Indian languages, then checked every translation automatically. About 4% had silently changed a number ("quarter kilo" became "paune do kilo"; a Bengali "1 dozen" became "1 hali", which is 4). Those were thrown out.
→ Trained Qwen3.5 2B and 4B with Adaption's AutoScientist, which searched for its own training recipe.
→ Wrote a second, blind test set before writing the v2 data rules, and locked it with a hash.

Exact-match accuracy, Test Set 1 / blind Test Set 2:
• Qwen3.5-2B, untrained: 14% / 10%
• Qwen3.5-4B, untrained: 68% / 59%
• VyaparParse-2B: 90% / 91%
• VyaparParse-4B: 98% / 93%

The 2B model, small enough to run on a cheap phone, now beats a model twice its size by 32 points on examples it has never seen.

Next: releasing both models and the dataset as open weights on Hugging Face and Kaggle.

#AdaptiveIntelligenceChallenge #Adaption #HackCulture #OpenWeights #IndicNLP #SmallLanguageModels #MadeInIndia
