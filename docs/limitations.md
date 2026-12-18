# Limitations

1. **Simulated data.** Every number comes from a simulator built to contain known effects
   (a bad courier region, intent-driven Search, demand-following Search spend). That makes
   scoring possible, but real data has messier problems: identity resolution, missing touchpoints,
   seasonality shocks.
2. **Template text.** Reviews are generated from templates with paraphrases, mixed opinions,
   Hinglish, emojis, typos, sarcasm and 4% label noise. Real reviews are far more varied; the
   96% sentiment accuracy is an upper bound for this setup, not a claim about production text.
3. **Best-ROI channel is often wrong.** Three channels have true ROIs within about 20% of each
   other; the calibrated MMM names the exact best one in 1 of 10 runs (6 of 10 within 15% of the
   best). It ranks channels well enough to reallocate budget profitably (86% of the best possible
   lift), but "which single channel is best" is beyond what 3 years of weekly data can settle here.
4. **Lift tests are simulated** with realistic sampling noise; the geo-lift ROI estimates feeding
   the MMM are drawn around the truth with a 20% standard deviation.
5. **Churn model gain is small.** AUC 0.84 vs 0.82 for recency alone: most churn signal is
   recency. The value is in the drivers analysis, not the score.
6. **Router is a small classifier.** 94% on held-out phrasings; it misreads some indirect
   questions. An LLM router can replace it (same interface).
7. **No live LLM numbers.** The LLM narrator is implemented and tested against a mocked API
   (honest brief passes; a brief with an invented number is replaced), but not benchmarked on a
   real model.
