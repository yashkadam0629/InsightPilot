"""Scores the analyst agent and the naive dashboard analyst against the simulator's truth.

For every world seed the agent answers one business question per intent (through the full
LangGraph pipeline: routing, tools, composition, verification); the naive analyst answers
the same questions with default methods. Each answer is checked against ground truth.
Separately: routing accuracy on held-out phrasings, and a narrator that injects false
numbers to test the verifier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..agent.analyst import Answer
from ..agent.graph import Analyst
from ..agent.tools import Toolbox, Workspace
from ..agent.verify import verify
from ..models.mmm import optimise_budget, true_response_fn
from ..sim.world import JOURNEY_CHANNELS, MEDIA_CHANNELS, build_world
from .naive import naive_answers

# one question per intent for the accuracy benchmark (phrased differently from router training)
QUESTIONS = {
    "churn": "Why are our customers leaving us?",
    "attribution": "Is last-click giving our channels the right credit for conversions?",
    "mmm": "Which media channel gives the best return, and which the worst?",
    "budget": "How should I split next quarter's media budget?",
    "forecast": "Can you forecast sales for the next quarter?",
    "clv": "How many orders will existing customers place in the next 6 months?",
    "voc": "What are people complaining about in reviews?",
    "lookalike": "Find me prospects that look like our best customers",
}

# held-out phrasings for the router (never in its training examples)
ROUTER_TEST = {
    "churn": ["What is making shoppers abandon us?", "Do complaints about cost explain attrition?", "Root cause of lost customers this year"],
    "attribution": ["Which touchpoints are undervalued in our funnel?", "How much credit does Display really deserve?", "Is our last click model lying to us?"],
    "mmm": ["What's the return on TV spend?", "Rank our media by ROI", "Is influencer marketing paying off?"],
    "budget": ["Where should we put more ad money?", "Give me a better split of the media budget", "How do we squeeze more sales from the same spend?"],
    "forecast": ["What revenue should we expect over the next 13 weeks?", "Project next quarter's sales", "Forecast weekly sales please"],
    "clv": ["What is our customer base worth over the next half year?", "Predict repeat purchases from current customers", "How many of our customers are still alive?"],
    "voc": ["Summarise customer feedback", "Which complaints show up most in reviews?", "Is delivery feedback worse in some cities?"],
    "segments": ["Split customers into RFM groups", "Which customers need reactivation?", "Show me our customer segments"],
    "lookalike": ["Who should our acquisition campaign target?", "Build an audience of people similar to top buyers", "Prospecting audience please"],
    "recommend": ["Suggest products for this shopper", "What should we cross-sell to C00007?", "Next best offer for a customer"],
    "out_of_scope": ["What's the weather in Mumbai?", "Write me a cover letter", "Who is the CEO of Google?"],
}


def truth_checks(world, ws, facts: dict) -> dict:
    t = world.truth
    res = {}
    if "churn" in facts:
        res["churn_drivers"] = set(facts["churn"].get("drivers") or []) == set(t["churn_drivers"])
    if "attribution" in facts:
        ts = t["attribution_true_share"]
        lt = __import__("insightpilot.models.attribution", fromlist=["x"]).rule_based(world.journeys, JOURNEY_CHANNELS)["last_touch"]
        a = facts["attribution"]
        res["attr_most_valuable"] = a.get("most_valuable_channel") == max(ts, key=ts.get)
        res["attr_overcredited"] = a.get("most_overcredited_by_last_touch") == max(ts, key=lambda c: lt[c] - ts[c])
        res["attr_undercredited"] = a.get("most_undercredited_by_last_touch") == max(ts, key=lambda c: ts[c] - lt[c])
    if "mmm" in facts:
        roi = t["media_roi"]
        best = facts["mmm"].get("best_roi_channel")
        res["mmm_best_strict"] = best == max(roi, key=roi.get)
        res["mmm_best_within_15pct"] = best is not None and roi[best] >= 0.85 * max(roi.values())
        res["mmm_worst"] = facts["mmm"].get("worst_roi_channel") == min(roi, key=roi.get)
    if "forecast" in facts:
        res["forecast_mape_under_5pct"] = facts["forecast"]["mape"] < 0.05
    if "clv" in facts:
        actual = int(t["holdout_tx"].sum())
        res["clv_orders_within_10pct"] = abs(facts["clv"]["expected_orders"] / actual - 1) < 0.10
    if "voc" in facts:
        ts_ = t["review_true_sentiment"]
        tt = t["review_true_topic"]
        neg = pd.Series(tt[ts_ == "negative"]).value_counts()
        res["voc_negative_share_within_2pp"] = abs(facts["voc"]["negative_share"] - (ts_ == "negative").mean()) < 0.02
        res["voc_top_complaint"] = facts["voc"]["top_complaint_topic"] == neg.index[0]
        res["voc_worst_delivery_region"] = facts["voc"]["worst_delivery_region"] == t["bad_courier_region"]
    return res


def numeric_scores(world, facts: dict) -> dict:
    t = world.truth
    out = {}
    if "budget" in facts:
        tf = true_response_fn(t["media_params"])
        cur = {c: float(world.media[f"spend_{c}"].mean()) for c in MEDIA_CHANNELS}
        val = lambda a: sum(float(tf(c, a[c])) for c in MEDIA_CHANNELS)
        oracle = optimise_budget(tf, MEDIA_CHANNELS, cur)
        out["budget_true_lift_pct"] = 100 * (val(facts["budget"]["plan"]) / val(cur) - 1)
        out["budget_oracle_lift_pct"] = 100 * (val(oracle) / val(cur) - 1)
    if "mmm" in facts and facts["mmm"].get("roi"):
        from scipy.stats import spearmanr
        est, tr = facts["mmm"]["roi"], t["media_roi"]
        out["mmm_roi_rank_corr"] = float(spearmanr([est[c] for c in MEDIA_CHANNELS], [tr[c] for c in MEDIA_CHANNELS])[0])
    if "lookalike" in facts:
        v = pd.Series(t["prospect_value"], index=world.prospects.prospect_id)
        top = set(v.sort_values(ascending=False).index[: len(v) // 10])
        ids = facts["lookalike"]["audience_ids"]
        out["lookalike_precision"] = len(top & set(ids)) / max(1, len(ids))
    return out


def agent_facts(analyst: Analyst) -> tuple[dict, dict]:
    facts, meta = {}, {}
    for intent, q in QUESTIONS.items():
        s = analyst.ask(q)
        a: Answer = s.get("answer")
        meta[intent] = {"routed_to": s["intent"], "issues": [i["code"] for i in s.get("issues", [])]}
        if a is None or s["intent"] != intent:
            facts[intent] = {}
            continue
        facts[intent] = {k: f.value for k, f in a.facts.items()}
        if intent == "mmm":
            facts[intent]["roi"] = {k[4:]: v for k, v in facts[intent].items() if k.startswith("roi_")}
    return facts, meta


def run(seeds=range(5)) -> dict:
    rows = []
    for seed in seeds:
        w = build_world(seed)
        ws = Workspace(w)
        analyst = Analyst(Toolbox(ws))
        af, meta = agent_facts(analyst)
        nf = naive_answers(ws)
        for who, f in (("agent", af), ("naive", nf)):
            rows.append({"seed": seed, "who": who, **truth_checks(w, ws, f), **numeric_scores(w, f),
                         "grounding_issues": sum(len(m["issues"]) for m in meta.values()) if who == "agent" else None})
    df = pd.DataFrame(rows)
    return {"per_seed": df.to_dict("records"), "summary": summarise(df)}


def summarise(df):
    out = {}
    for who, g in df.groupby("who"):
        d = {}
        for c in g.columns:
            if c in ("seed", "who", "grounding_issues"):
                continue
            col = g[c].dropna()
            if col.dtype == bool or set(col.unique()) <= {True, False}:
                d[c] = round(float(col.astype(float).mean()), 3)
            else:
                d[c] = round(float(col.mean()), 3)
        bin_cols = [c for c in g.columns if c not in ("seed", "who", "grounding_issues") and set(g[c].dropna().unique()) <= {True, False}]
        d["checks_passed"] = round(float(g[bin_cols].astype(float).values.mean()), 3)
        out[who] = d
    return out


def router_eval(router) -> dict:
    total, right, wrong = 0, 0, []
    for intent, qs in ROUTER_TEST.items():
        for q in qs:
            got, conf = router.route(q)
            if conf < 0.2:
                got = "out_of_scope"
            total += 1
            right += got == intent
            if got != intent:
                wrong.append({"question": q, "expected": intent, "got": got, "confidence": round(conf, 3)})
    return {"questions": total, "accuracy": round(right / total, 3), "errors": wrong}


def verifier_stress(analyst: Analyst, trials: int = 40, seed: int = 0) -> dict:
    """A narrator that lies: changes one number in the brief. How often does verification catch it,
    and how often does it wrongly flag an honest brief?"""
    r = np.random.default_rng(seed)
    caught, honest_flags, n = 0, 0, 0
    import re
    for intent, q in list(QUESTIONS.items()) * (trials // len(QUESTIONS) + 1):
        if n >= trials:
            break
        s = analyst.ask(q)
        a = s.get("answer")
        if a is None:
            continue
        calls = {c: res for c, _, res in s["calls"]}
        honest_flags += bool(verify(a, calls))
        nums = [m for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", a.narrative) if float(m.group().replace(",", "")) not in (10, 13, 26, 50, 70, 100)]
        if not nums:
            continue
        m = nums[r.integers(len(nums))]
        x = float(m.group().replace(",", ""))
        fake = x * r.choice([0.6, 1.4, 2.0]) + (1 if x < 3 else 0)
        txt = a.narrative[:m.start()] + (f"{fake:.1f}" if "." in m.group() else f"{fake:,.0f}") + a.narrative[m.end():]
        orig = a.narrative
        a.narrative = txt
        caught += bool([i for i in verify(a, calls) if i["code"] == "unsupported_number"])
        a.narrative = orig
        n += 1
    return {"lying_briefs": n, "caught": caught, "catch_rate": round(caught / max(1, n), 3), "honest_briefs_flagged": honest_flags}
