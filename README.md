# InsightPilot

[![ci](https://github.com/yashkadam0629/InsightPilot/actions/workflows/ci.yml/badge.svg)](https://github.com/yashkadam0629/InsightPilot/actions/workflows/ci.yml)

**An agentic customer and marketing analyst that answers business questions the way a careful
analyst would, with every number it states traced back to the analysis that produced it.**

You ask "Why are customers leaving?", "Is last-click giving Search too much credit?" or "How
should I split next quarter's media budget?". A LangGraph agent then:

1. routes the question;
2. plans which analyses to run;
3. calls the tools: CLV, churn drivers, Voice of Customer, attribution with lift tests, a
   calibrated marketing mix model, lookalikes and recommendations;
4. writes a brief with recommended actions;
5. verifies that every fact and every number in the brief matches a tool output before showing it.

![Ask the analyst](docs/img/ask_attribution.png)

The data is a **simulated customer data platform with planted ground truth**, so every answer can
be scored. Each simulated company has:

- 6,000 customers, about 40k transactions and 12k reviews (with Hinglish, emojis and sarcasm);
- 40k multi-touch journeys;
- 3 years of weekly media spend and sales;
- 20k prospects and 30 products.

The traps that catch real teams are built in:

- A courier problem in one region drives churn.
- Price complaints look related to churn but aren't.
- High-intent shoppers search the brand just before buying, so Search looks causal.
- Search spend follows seasonal demand, so naive regressions over-credit it.

## Results (10 simulated companies)

**Answers checked against ground truth:** the agent passes **84%** of the checks, against **18%**
for a "dashboard analyst" who uses the usual defaults (last-click, raw churn comparisons, keyword
sentiment, OLS on spend, historical purchase rates).

![answers](results/figures/answers_agent_vs_naive.png)

| | Agent | Dashboard analyst |
|---|---|---|
| Churn drivers (delivery + support, *not* price) | 90% | 0% |
| Channel that last-click over-credits / under-credits | 100% / 90% | – |
| 6-month orders within 10% of actual | 100% | 0% (forecast +115%) |
| 13-week sales forecast error < 5% | 100% | 10% |
| Same budget reallocated: true media-sales change | **+5.5%** (best possible +6.4%) | **−10.0%** |
| Lookalike audience precision (true top-decile prospects) | 43% | 35% (demographic rule), 10% random |

**Model quality**

| | Ours | Baseline |
|---|---|---|
| CLV (BG/NBD + Gamma-Gamma, from scratch with scipy): 6-month orders error | −0.2% | +115% (historical rate) |
| Review sentiment accuracy (1,500 labelled reviews) | 95.9% | 80.2% (keywords) |
| …on sarcastic reviews | 95% | 60% |
| Attribution error vs true incremental shares | 0.15 (lift tests) | 1.09 last-touch, 0.49 Shapley, 0.55 Markov |
| Media ROI error | 29% (experiment-calibrated MMM) | 44% (plain MMM), 141% (OLS) |
| Churn AUC | 0.841 | 0.822 (recency only) |
| Recommendations hit@5 | 64.3% (item CF) | 57.9% (popular) |

![attribution](results/figures/attribution_search_share.png)

**Agent plumbing**

- The verifier caught **78 of 80** briefs with one planted false number, and flagged **0** honest briefs.
- The router is **94%** accurate on held-out phrasings; off-topic questions go to a clarify step instead of a guess.
- When the LLM narrator writes a number the tools never produced, the brief is replaced before anyone sees it (tested).

![budget](results/figures/budget_true_lift.png)

**Where it falls short** (more in [docs/limitations.md](docs/limitations.md)):

- **Best-ROI channel.** Three media channels have true ROIs within about 20% of each other. The
  model names the exact best one in only 1 of 10 runs (6 of 10 within 15% of the best), even though
  its budget plan captures 86% of the best possible lift.
- **Churn model.** It adds little over recency alone.
- **Template data.** Reviews come from templates, so the text is cleaner than real data.

## What's inside

| Area | Method |
|---|---|
| Segments | RFM scores and rule-based segments, each with an action |
| CLV | BG/NBD for purchases and dropout, Gamma-Gamma for order value; MLE with scipy |
| Voice of Customer | Word and character TF-IDF with logistic regression for sentiment and topic; NMF theme discovery; topic × region breakdown |
| Churn | Gradient boosting for risk; logistic regression with value, tenure and recency controls plus bootstrap CIs for drivers; naive table alongside |
| Attribution | Last, first and linear touch; Markov removal effect; Shapley values; simulated holdout lift tests |
| Media mix | Geometric adstock, Hill saturation, trend and Fourier seasonality; non-negative coefficients; geo-lift ROI priors; budget optimiser with ±50% guardrails; 13-week backtest |
| Audience | Lookalike (seed = top-decile predicted CLV); item-to-item collaborative filtering |
| Agent | LangGraph state machine (route, plan, act, compose, verify), 11 JSON tools with call ids, cited facts, a numeric verifier, and an optional Anthropic/OpenAI-compatible narrator |

## Quick start

```bash
pip install -r requirements.txt
uvicorn insightpilot.api.app:app --reload        # http://localhost:8000  (Ask + Benchmark tabs)
python scripts/run_benchmark.py --seeds 10       # about 2 min; results/benchmark.json
python scripts/generate_report.py                # results/report.md + figures
pytest -q                                        # 23 tests
```

```python
from insightpilot.sim.world import build_world
from insightpilot.agent.tools import Workspace, Toolbox
from insightpilot.agent.graph import Analyst

analyst = Analyst(Toolbox(Workspace(build_world(0))))
state = analyst.ask("Why are our customers leaving?")
print(state["answer"].narrative)
for f in state["answer"].facts.values():
    print(f.label, f.value, f.call_id, f.path)
```

The LLM narrator is optional; everything works offline. To turn it on, set
`INSIGHTPILOT_LLM=anthropic` with `ANTHROPIC_API_KEY`. For `openai`, set `OPENAI_API_KEY`;
`OPENAI_BASE_URL` also works with a local model such as Ollama or vLLM.

![churn answer](docs/img/ask_churn.png)

## Layout

```
insightpilot/
  sim/world.py          simulated CDP + ground truth + lift / geo-lift experiments
  models/               rfm, clv, voc, churn, attribution, mmm, audience
  agent/                tools (Workspace, Toolbox), router, analyst (plans + composers),
                        verify, graph (LangGraph), llm (optional narrator)
  eval/                 naive "dashboard analyst", benchmark checks, router + verifier tests
  api/app.py            FastAPI
web/                    Ask / Benchmark UI
scripts/                run_benchmark.py, generate_report.py
docs/                   architecture, limitations
```

MIT licence.
