A 2B model wrote valid JSON 92% of the time.

It was right 14% of the time.

That gap is why I'm building VyaparParse for the Adaptive Intelligence Challenge by Adaption × HackCulture.

Millions of Indian kirana shops take orders on WhatsApp, in messages like:
"bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"

A general model produces neat-looking JSON. A shopkeeper needs 2.5 kg flour, 250 g cumin, coriander with no fixed quantity, home delivery, on credit. Getting there means knowing that paav = 0.25 and dhai = 2.5, that "10 rupay ka" is a price, not a quantity, and that "do" means 2 in "do kilo" but "give" in "bhej do".

What I built this week:
→ Hand-wrote a 101-case test set before generating a single training row (Hindi product names, paav/dhai/darjan, price and phone-number distractors, "nahi nahi 12" self-corrections, Devanagari, Marathi, Bengali, Tamil, Gujarati).
→ A data generator that writes the correct JSON first and the message second, so every label is right by construction.
→ Used Adaption's localization to turn ~60,000 orders into 10 Indian languages, then checked every translation automatically. About 4% had silently changed a number ("quarter kilo" became "paune do kilo"; a Bengali "1 dozen" became "1 hali", which is 4). Only translations that kept every quantity made it into training.
→ Fine-tuned Qwen3.5-2B with Adaption's AutoScientist, which chose its own training recipe over several iterations.
→ Then wrote a second, blind test set after training, so the model couldn't have seen it coming.

Exact-match accuracy (same prompt for every model):
• Qwen3.5-2B, untrained: 14% · 10% on the blind set
• Qwen3.5-4B, untrained: 68% · 59%
• VyaparParse-2B: 88% · 80%

A model half the size beats the bigger one by 20 points, on a test set it never saw, and it's small enough to run on a cheap phone.

Next up: a 4B sibling trained on the 25k-row multilingual set, and an open release of the model and dataset on Hugging Face and Kaggle.

#AdaptiveIntelligenceChallenge #Adaption #HackCulture #OpenWeights #IndicNLP #SmallLanguageModels
