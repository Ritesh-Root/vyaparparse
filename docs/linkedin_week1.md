A 2B model wrote valid JSON 92% of the time.

It was right 12% of the time.

That gap is why I'm building VyaparParse for the Adaptive Intelligence Challenge by Adaption Labs × HackCulture.

The problem: millions of Indian kirana shops take orders on WhatsApp, in messages like
"bhaiya dhai kilo aata, paav kilo jeera aur 10 rupay ka dhaniya bhej do, udhaar likh lena"

A general model sees valid-looking JSON. A shopkeeper sees 2.5 kg flour, 250 g cumin, coriander with no fixed quantity, home delivery, on credit. Getting that right means knowing that paav = 0.25, dhai = 2.5, that "10 rupay ka" is not a quantity, and that "do" means 2 in "do kilo" but "give" in "bhej do".

What I did this week:
→ Hand-wrote a 101-case test set before generating a single training row: Hindi product names, paav/dhai/darjan, price and phone-number distractors, "nahi nahi 12" self-corrections, Devanagari, Marathi, Bengali, Tamil and Gujarati.
→ Built a generator that writes the correct JSON first and then the message, so every label is correct by construction.
→ Used Adaption's localization to turn those messages into 9 Indian languages, then caught a real problem: about 30% of the translations silently changed meaning ("quarter kilo" became "paune do kilo", a Bengali "1 dozen" became "1 hali" = 4). A number-preservation check keeps only translations that provably kept every quantity.
→ Fine-tuned Qwen3.5-2B with Adaption's AutoScientist, which picked its own training recipe across iterations.

Exact-match accuracy on the held-out test set:
• Qwen3.5-2B, untrained: 11.9%
• Qwen3.5-4B, untrained: 64.4%
• VyaparParse-2B (fine-tuned): 89.1%

A model half the size now beats the bigger one by 25 points, and is small enough to run on a cheap phone.

Next week: a second blind test set (frozen before any new training rules were written), a 4B sibling, and releasing the model and dataset as open weights on Hugging Face and Kaggle.

#AdaptiveIntelligenceChallenge #Adaption #HackCulture #OpenWeights #IndicNLP #SmallLanguageModels

@Adaption Labs @HackCulture
