"""Full benchmark. python scripts/run_benchmark.py --seeds 10  ->  results/benchmark.json"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from insightpilot.agent.graph import Analyst                       # noqa: E402
from insightpilot.agent.router import Router                       # noqa: E402
from insightpilot.agent.tools import Toolbox, Workspace            # noqa: E402
from insightpilot.eval.benchmark import (agent_facts, numeric_scores, router_eval, summarise,  # noqa: E402
                                         truth_checks, verifier_stress)
from insightpilot.eval.naive import naive_answers                  # noqa: E402
from insightpilot.models import attribution as att                 # noqa: E402
from insightpilot.models.audience import evaluate_recs             # noqa: E402
from insightpilot.models.clv import evaluate_clv                   # noqa: E402
from insightpilot.models.mmm import MMM, naive_ols_roi             # noqa: E402
from insightpilot.sim.world import CAL_END, JOURNEY_CHANNELS, MEDIA_CHANNELS, build_world, journey_lift_test  # noqa: E402


def model_metrics(w, ws) -> dict:
    t = w.truth
    ids = w.customers.customer_id
    m = {}
    m["clv"] = evaluate_clv(ws.clv[0], pd.Series(t["holdout_tx"], index=ids), pd.Series(t["holdout_rev"], index=ids))
    m["voc"] = ws.voc[1]
    _, pred, drv = ws.churn
    m["churn"] = {"auc": pred["auc"], "drivers": drv["drivers"], "adjusted": drv["adjusted"], "naive": drv["naive"]}
    meth = att.rule_based(w.journeys, JOURNEY_CHANNELS)
    meth["markov"] = att.markov(w.journeys, JOURNEY_CHANNELS)
    meth["shapley"] = att.shapley(w.journeys, JOURNEY_CHANNELS)
    meth["lift_tests"] = att.lift_shares({c: journey_lift_test(w, c, seed=w.seed) for c in JOURNEY_CHANNELS})
    m["attribution"] = {k: v["total_abs_error"] for k, v in att.compare_to_truth(meth, t["attribution_true_share"]).items()}
    m["attribution_search_share"] = {k: round(v["Search"], 4) for k, v in meth.items()} | {"truth": round(t["attribution_true_share"]["Search"], 4)}
    true_roi = t["media_roi"]
    err = lambda roi: float(np.mean([abs(roi[c] / true_roi[c] - 1) for c in MEDIA_CHANNELS]))
    plain = MMM(MEDIA_CHANNELS).fit(w.media)
    m["mmm_roi_mape"] = {"naive_ols": round(err(naive_ols_roi(w.media, MEDIA_CHANNELS)), 4), "mmm": round(err(plain.roi()), 4),
                         "mmm_calibrated": round(err(ws.mmm[0].roi()), 4)}
    m["recs"] = evaluate_recs(ws.itemcf, w.transactions, CAL_END)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    rows, models = [], []
    for seed in range(a.seeds):
        w = build_world(seed)
        ws = Workspace(w)
        analyst = Analyst(Toolbox(ws))
        af, meta = agent_facts(analyst)
        nf = naive_answers(ws)
        for who, f in (("agent", af), ("naive", nf)):
            rows.append({"seed": seed, "who": who, **truth_checks(w, ws, f), **numeric_scores(w, f),
                         "grounding_issues": sum(len(x["issues"]) for x in meta.values()) if who == "agent" else None})
        models.append(model_metrics(w, ws))
        if seed == 0:
            stress = verifier_stress(analyst, trials=80)
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)

    def avg(path):
        vals = []
        for mm in models:
            cur = mm
            for p in path:
                cur = cur[p]
            vals.append(cur)
        return round(float(np.mean(vals)), 4)

    model_summary = {
        "clv_mae_orders": {"bgnbd": avg(["clv", "mae_orders", "bgnbd"]), "naive": avg(["clv", "mae_orders", "naive"])},
        "clv_total_orders_error_pct": {k: round(float(np.mean([100 * (mm["clv"]["total_orders"][k] / mm["clv"]["total_orders"]["actual"] - 1) for mm in models])), 2)
                                       for k in ("bgnbd", "naive")},
        "clv_top10_capture": {"bgnbd": avg(["clv", "top10_revenue_capture", "bgnbd"]), "naive": avg(["clv", "top10_revenue_capture", "naive"])},
        "voc_sentiment_accuracy": {"model": avg(["voc", "sentiment_accuracy", "model"]), "lexicon": avg(["voc", "sentiment_accuracy", "lexicon"])},
        "voc_topic_accuracy": {"model": avg(["voc", "topic_accuracy", "model"]), "lexicon": avg(["voc", "topic_accuracy", "lexicon"])},
        "voc_sarcasm_accuracy": {"model": avg(["voc", "sarcasm_sentiment_accuracy", "model"]), "lexicon": avg(["voc", "sarcasm_sentiment_accuracy", "lexicon"])},
        "churn_auc": {k: avg(["churn", "auc", k]) for k in ("gradient_boosting", "recency_only", "bgnbd_expected_orders_only")},
        "churn_drivers_recovered": round(float(np.mean([set(mm["churn"]["drivers"]) == {"delivery", "support"} for mm in models])), 3),
        "churn_adjusted_or": {c: avg(["churn", "adjusted", c, "odds_ratio"]) for c in ("delivery", "support", "price", "quality")},
        "attribution_total_abs_error": {k: avg(["attribution", k]) for k in models[0]["attribution"]},
        "attribution_search_share": {k: avg(["attribution_search_share", k]) for k in models[0]["attribution_search_share"]},
        "mmm_roi_mean_abs_pct_error": {k: avg(["mmm_roi_mape", k]) for k in models[0]["mmm_roi_mape"]},
        "recs_hit_rate@5": {"item_cf": avg(["recs", "hit_rate@5", "item_cf"]), "popularity": avg(["recs", "hit_rate@5", "popularity"])},
    }
    res = {"config": {"seeds": a.seeds, "seconds": round(time.time() - t0, 1)}, "answers": summarise(df), "per_seed": df.to_dict("records"),
           "models": model_summary, "router": router_eval(Router()), "verifier_stress": stress}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("answers", "models", "verifier_stress")}, indent=1, default=str))
    print("router", res["router"]["accuracy"])


if __name__ == "__main__":
    main()
