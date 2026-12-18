# Architecture

```
                 simulated CDP (sim/world.py)                              ground truth (World.truth)
   customers · transactions · reviews · journeys · media · prospects      never visible to the agent
                               │
                 ┌─────────────┴──────────────┐
                 │ Workspace: fitted models    │  RFM · BG/NBD + Gamma-Gamma · VoC (TF-IDF + LR, NMF)
                 │ (cached per CDP snapshot)   │  churn (GBM + adjusted logistic) · attribution
                 └─────────────┬──────────────┘  (rules, Markov, Shapley, lift tests) · MMM (adstock,
                               │                 Hill, experiment priors) · lookalike · item CF
                 ┌─────────────┴──────────────┐
                 │ Toolbox: 11 JSON tools      │  every call logged with an id
                 └─────────────┬──────────────┘
                               │
     LangGraph:  route ─▶ plan ─▶ act ─▶ compose ─▶ verify ─▶ END
                   │                        ▲          │
                   └─▶ clarify (off-topic)  └─retry────┤ (LLM brief failed: retry once with template)
                                                       └─▶ fallback (withhold the brief)
```

## Why each piece exists

| Piece | The mistake it prevents |
|---|---|
| Adjusted churn drivers (controls + bootstrap CI) | Blaming a complaint type that is just common among customers who were going to leave anyway (price, in the simulation) |
| Lift tests next to Markov / Shapley | Trusting any observational attribution: high-intent users search the brand right before buying, so every path-based method over-credits Search |
| Experiment-calibrated MMM + spend guardrails | Search spend follows demand, so plain regressions credit Search for seasonality; an uncalibrated curve can move the whole budget the wrong way |
| BG/NBD instead of historical rate | Assuming every past customer is still alive (doubles the forecast) |
| Supervised VoC on a small labelled sample | Keyword rules miss sarcasm ("great, only 9 days late 🙄"), mixed reviews and Hinglish |
| Cited facts + numeric verifier | An LLM brief that invents or rounds numbers the tools never produced |

## Facts and verification

Composers return `facts`: values cited to `call_id → path` in a tool result, or derived from other
facts. The verifier re-resolves every citation, checks derived facts exist, and checks every number
written in the narrative matches a fact (as written, as a percentage or rounded). An LLM narrator
only rewrites prose around those facts; if its brief fails verification it is never shown.
