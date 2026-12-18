# InsightPilot benchmark

10 simulated companies (each: 6,000 customers, 40,000 journeys, 156 weeks of media, 20,000 prospects). Runtime 129.2 s.

## Answers checked against ground truth

| Question | Agent | Dashboard analyst |
|---|---|---|
| Churn drivers (delivery, support; not price) | 90% | 0% |
| Most valuable channel | 80% | 0% |
| Channel last-click over-credits | 100% | 0% |
| Channel last-click under-credits | 90% | 0% |
| Best-ROI media channel (exact) | 10% | 0% |
| Best-ROI channel (within 15% of best) | 60% | 0% |
| Worst-ROI media channel | 80% | 10% |
| 13-week forecast error < 5% | 100% | 10% |
| 6-month orders within 10% | 100% | 0% |
| Negative review share within 2 pts | 100% | 0% |
| Top complaint topic | 100% | 100% |
| Region with worst delivery | 100% | 100% |
| **All checks** | **84%** | **18%** |

Budget reallocation, true media-sales change: agent +5.5%, dashboard -10.0%, best possible +6.4%.
Lookalike audience precision (true top-decile prospects): agent 43%, demographic rule 35%, random 10%.
Media ROI rank correlation with truth (Spearman): agent 0.61, OLS -0.66.

## Models

| Model | Ours | Baseline |
|---|---|---|
| CLV: total 6-month orders error | -0.2% (BG/NBD) | +115.2% (historical rate) |
| CLV: per-customer MAE (orders) | 1.27 | 2.35 |
| CLV: top-10% revenue captured | 46.6% | 42.6% |
| Review sentiment accuracy | 95.9% | 80.2% (keywords) |
| Review topic accuracy | 96.8% | 83.9% |
| Sarcastic reviews, sentiment | 95% | 60% |
| Churn AUC | 0.841 (GBM) | 0.822 (recency) / 0.835 (BG/NBD) |
| Churn drivers recovered (delivery+support, not price) | 90% of companies | - |
| Attribution total abs. error | 0.15 (lift tests) | last-touch 1.09, Shapley 0.49, Markov 0.55 |
| Media ROI mean abs. error | 29% (calibrated MMM) | 44% (plain MMM), 141% (OLS) |
| Recommendations hit@5 | 64.3% (item CF) | 57.9% (popular) |

## Agent plumbing

- Router on held-out phrasings: 94% of 33 (errors listed in benchmark.json).
- Verifier: caught 78 of 80 briefs with one planted false number; honest briefs flagged: 0.
- Grounding issues in the agent's own answers across all runs: 0.

![answers](figures/answers_agent_vs_naive.png)

![attribution](figures/attribution_search_share.png)

![budget](figures/budget_true_lift.png)

![models](figures/model_quality.png)
