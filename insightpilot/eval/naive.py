"""The "dashboard analyst" baseline: the same questions answered with the methods most teams
default to: last-click attribution, raw churn-rate comparisons, keyword sentiment, OLS on
raw spend, historical-average purchase rates, hand-made audience rules, popular items."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models import attribution as att
from ..models.audience import rule_audience
from ..models.mmm import naive_ols_roi, optimise_budget
from ..models.voc import lexicon_baseline
from ..sim.world import CAL_END, JOURNEY_CHANNELS, MEDIA_CHANNELS


def naive_answers(ws) -> dict[str, dict]:
    w = ws.w
    out = {}
    # churn: complaints ever (keyword-tagged) vs churn rate
    lex = lexicon_baseline(w.reviews.text)
    rv = w.reviews.assign(topic=lex.topic.values, sentiment=lex.sentiment.values)
    rv = rv[(rv.week < CAL_END) & (rv.sentiment == "negative")]
    hold = w.transactions[w.transactions.week >= CAL_END].groupby("customer_id").size()
    churned = (hold.reindex(ws.rfm.index).fillna(0) == 0)
    drivers = []
    for c in ["delivery", "price", "quality", "support"]:
        who = set(rv[rv.topic == c].customer_id)
        m = ws.rfm.index.isin(list(who))
        if m.sum() and churned[m].mean() > 1.1 * churned[~m].mean():
            drivers.append(c)
    out["churn"] = {"drivers": drivers}
    # attribution: last touch
    lt = att.rule_based(w.journeys, JOURNEY_CHANNELS)["last_touch"]
    out["attribution"] = {"most_valuable_channel": max(lt, key=lt.get), "most_overcredited_by_last_touch": None,
                          "most_undercredited_by_last_touch": None}
    # mmm: OLS on raw spend
    roi = naive_ols_roi(w.media, MEDIA_CHANNELS)
    out["mmm"] = {"best_roi_channel": max(roi, key=roi.get), "worst_roi_channel": min(roi, key=roi.get), "roi": roi}
    cur = {c: float(w.media[f"spend_{c}"].mean()) for c in MEDIA_CHANNELS}
    out["budget"] = {"plan": optimise_budget(lambda c, x: max(roi[c], 0) * np.asarray(x, float), MEDIA_CHANNELS, cur)}
    # forecast: seasonal naive (same weeks last year, scaled)
    s = w.media.sales.to_numpy(float)
    h = 13
    sn = s[-h - 52:-52] * (s[-h - 13:-h].mean() / s[-h - 65:-52].mean())
    out["forecast"] = {"mape": float(np.mean(np.abs(sn - s[-h:]) / s[-h:]))}
    # clv: historical rate, no dropout
    from ..models.clv import clv_table
    out["clv"] = {"expected_orders": float(ws.clv[0].naive_orders.sum())}
    # voc: keyword rules
    allrv = w.reviews.assign(topic=lex.topic.values, sentiment=lex.sentiment.values).merge(w.customers[["customer_id", "region"]], on="customer_id")
    neg = allrv[allrv.sentiment == "negative"]
    d = allrv[allrv.topic == "delivery"].groupby("region").sentiment.apply(lambda x: (x == "negative").mean())
    out["voc"] = {"negative_share": float((allrv.sentiment == "negative").mean()), "top_complaint_topic": str(neg.topic.value_counts().index[0]),
                  "worst_delivery_region": str(d.idxmax())}
    # lookalike: demographic rule
    sel = rule_audience(w.prospects, 2000 / len(w.prospects))
    out["lookalike"] = {"audience_ids": w.prospects.prospect_id[sel.values].tolist()}
    return out
