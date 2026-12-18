"""The analyst's toolbox: every analysis is a tool with a JSON-schema, every call is logged
with an id, and every result is plain JSON so numbers in an answer can be traced back.

The heavy models are fitted lazily once per workspace and cached.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..models import attribution as att
from ..models.audience import ItemCF, evaluate_lookalike, lookalike
from ..models.churn import churn_drivers, churn_frame, predict_churn
from ..models.clv import clv_table
from ..models.mmm import MMM, forecast_eval, optimise_budget
from ..models.rfm import rfm_scores, rfm_table, segment_summary
from ..models.voc import discover_themes, topic_sentiment, train_and_evaluate
from ..sim.world import CAL_END, JOURNEY_CHANNELS, MEDIA_CHANNELS, World, geo_lift_experiment, journey_lift_test

EXPERIMENTED_MEDIA = ["TV", "Search", "Social"]        # channels with a geo-lift study on file


def _r(x, n=4):
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), n)
    if isinstance(x, np.integer):
        return int(x)
    return x


class Workspace:
    """Fitted models over one CDP snapshot (the World minus its ground truth)."""

    def __init__(self, world: World):
        self.w = world
        self.ids = world.customers.customer_id

    @cached_property
    def rfm(self):
        return rfm_table(self.w.transactions, CAL_END)

    @cached_property
    def scored_rfm(self):
        return rfm_scores(self.rfm)

    @cached_property
    def clv(self):
        return clv_table(self.rfm)

    @cached_property
    def voc(self):
        model, metrics = train_and_evaluate(self.w.reviews)
        sc = self.w.reviews.copy()
        p = model.predict(sc.text)
        sc["topic"], sc["sentiment"] = p.topic.values, p.sentiment.values
        sc = sc.merge(self.w.customers[["customer_id", "region"]], on="customer_id", how="left")
        return model, metrics, sc

    @cached_property
    def churn(self):
        # observed churn label: no purchase in the last 26 weeks of data (the CDP knows this; the
        # holdout window is the "most recent half year" the analyst looks back on)
        hold = self.w.transactions[self.w.transactions.week >= CAL_END].groupby("customer_id").size()
        df = churn_frame(self.rfm, self.w.customers, self.voc[2], hold, CAL_END, self.clv[0])
        return df, predict_churn(df), churn_drivers(df)

    @cached_property
    def mmm(self):
        priors = {c: (e["roi_estimate"], e["roi_sd"]) for c in EXPERIMENTED_MEDIA for e in [geo_lift_experiment(self.w, c, self.w.seed)]}
        return MMM(MEDIA_CHANNELS, priors=priors).fit(self.w.media), priors

    @cached_property
    def itemcf(self):
        return ItemCF().fit(self.w.transactions[self.w.transactions.week < CAL_END])


@dataclass
class Call:
    call_id: str
    tool: str
    args: dict
    result: Any
    ms: float


@dataclass
class Toolbox:
    ws: Workspace
    calls: list[Call] = field(default_factory=list)

    SPECS = {
        "segments": ("RFM segments with size, revenue share, next-6-month revenue per customer and the recommended action.", {}),
        "clv_forecast": ("BG/NBD + Gamma-Gamma forecast of orders and revenue for the next `weeks`, plus the top-decile customers.", {"weeks": "integer"}),
        "churn_analysis": ("Churn rate, churn-model AUC, and churn drivers: naive with/without rates and adjusted odds ratios with 95% CIs.", {}),
        "voc_insights": ("Review analytics: sentiment/topic model accuracy, negative share by topic, by topic and region, and unsupervised themes.", {}),
        "attribution": ("Channel credit shares under last-touch, first-touch, linear, Markov and Shapley.", {}),
        "lift_test": ("Run a holdout conversion-lift experiment for one journey channel; returns incremental conversions with a 95% CI.", {"channel": "string"}),
        "mmm_roi": ("Experiment-calibrated marketing mix model: ROI, contribution and adstock/saturation per media channel.", {}),
        "budget_plan": ("Reallocate the same weekly media budget by fitted marginal response (each channel within -50%..+50%).", {}),
        "sales_forecast": ("13-week out-of-sample sales forecast from the MMM vs a seasonal-naive forecast.", {}),
        "lookalike_audience": ("Prospects most similar to the top-decile predicted-CLV customers.", {"size": "integer"}),
        "recommend_products": ("Item-to-item collaborative-filtering recommendations for one customer.", {"customer_id": "string", "k": "integer"}),
    }

    def schemas(self) -> list[dict]:
        return [{"name": n, "description": d, "input_schema": {"type": "object", "properties": {k: {"type": v} for k, v in a.items()}}}
                for n, (d, a) in self.SPECS.items()]

    def call(self, name: str, **args) -> tuple[str, dict]:
        if name not in self.SPECS:
            raise KeyError(f"unknown tool {name}")
        t0 = time.perf_counter()
        res = _r(getattr(self, "_" + name)(**args))
        cid = f"call_{len(self.calls) + 1}"
        self.calls.append(Call(cid, name, args, res, round((time.perf_counter() - t0) * 1000, 1)))
        return cid, res

    def get(self, call_id):
        return next((c for c in self.calls if c.call_id == call_id), None)

    # ------------------------------------------------------------------ tools
    def _segments(self):
        hold = self.ws.w.transactions[self.ws.w.transactions.week >= CAL_END].groupby("customer_id").amount.sum()
        t = segment_summary(self.ws.scored_rfm, hold.reindex(self.ws.scored_rfm.index).fillna(0))
        return {"segments": [{"segment": s, **row} for s, row in t.to_dict("index").items()], "customers": int(len(self.ws.scored_rfm))}

    def _clv_forecast(self, weeks: int = 26):
        tbl, params = clv_table(self.ws.rfm, horizon_weeks=weeks) if weeks != 26 else self.ws.clv
        top = tbl.pred_revenue.sort_values(ascending=False)
        n10 = max(1, len(top) // 10)
        return {"horizon_weeks": weeks, "customers": int(len(tbl)), "expected_orders": float(tbl.pred_orders.sum()),
                "expected_revenue": float(tbl.pred_revenue.sum()), "expected_margin_clv": float(tbl.clv_margin.sum()),
                "expected_active_customers": float(tbl.p_alive.sum()),
                "top_decile_revenue_share": float(top.iloc[:n10].sum() / top.sum()),
                "top_customers": [{"customer_id": i, "pred_revenue": float(v)} for i, v in top.iloc[:5].items()],
                "model": params}

    def _churn_analysis(self):
        df, pred, drv = self.ws.churn
        risk = pred["risk"]
        return {"customers": int(len(df)), "churn_rate": pred["churn_rate"], "auc": pred["auc"],
                "high_risk_customers": int((risk > 0.7).sum()), "naive": drv["naive"], "adjusted": drv["adjusted"],
                "drivers": drv["drivers"], "not_drivers": drv["not_drivers"]}

    def _voc_insights(self):
        _, metrics, sc = self.ws.voc
        ts = topic_sentiment(sc)
        reg = topic_sentiment(sc, "region")
        deliv = reg.loc["delivery"].neg_share.sort_values(ascending=False)
        neg = sc[sc.sentiment == "negative"].topic.value_counts()
        return {"reviews": int(len(sc)), "negative_share": float((sc.sentiment == "negative").mean()), "model_metrics": metrics,
                "by_topic": {t: {"reviews": int(r.reviews), "neg_share": float(r.neg_share)} for t, r in ts.iterrows()},
                "top_complaint_topic": str(neg.index[0]), "complaints_by_topic": {k: int(v) for k, v in neg.items()},
                "delivery_neg_share_by_region": {k: float(v) for k, v in deliv.items()}, "worst_delivery_region": str(deliv.index[0]),
                "themes": discover_themes(sc.text)}

    def _attribution(self):
        j = self.ws.w.journeys
        m = att.rule_based(j, JOURNEY_CHANNELS)
        m["markov"] = att.markov(j, JOURNEY_CHANNELS)
        m["shapley"] = att.shapley(j, JOURNEY_CHANNELS)
        return {"users": int(len(j)), "conversion_rate": float(j.converted.mean()), "shares": m}

    def _lift_test(self, channel: str):
        if channel not in JOURNEY_CHANNELS:
            raise ValueError(f"channel must be one of {JOURNEY_CHANNELS}")
        return journey_lift_test(self.ws.w, channel, seed=self.ws.w.seed)

    def _mmm_roi(self):
        m, priors = self.ws.mmm
        con, roi = m.contributions(), m.roi()
        spend = {c: float(self.ws.w.media[f"spend_{c}"].sum()) for c in MEDIA_CHANNELS}
        return {"weeks": int(len(self.ws.w.media)), "validation_mape": float(m.val_mape),
                "channels": {c: {"roi": roi[c], "contribution": con[c], "spend": spend[c], "adstock_decay": m.params[c][0],
                                 "half_saturation_weekly": m.params[c][1] * (1 - m.params[c][0])} for c in MEDIA_CHANNELS},
                "calibrated_with_experiments": {c: {"roi": p[0], "sd": p[1]} for c, p in priors.items()},
                "best_roi_channel": max(roi, key=roi.get), "worst_roi_channel": min(roi, key=roi.get)}

    def _budget_plan(self):
        m, _ = self.ws.mmm
        cur = {c: float(self.ws.w.media[f"spend_{c}"].mean()) for c in MEDIA_CHANNELS}
        new = optimise_budget(m.steady_response, MEDIA_CHANNELS, cur)
        f = lambda a: sum(float(m.steady_response(c, a[c])) for c in MEDIA_CHANNELS)
        return {"weekly_budget": sum(cur.values()), "current": cur, "proposed": new,
                "change_pct": {c: 100 * (new[c] / cur[c] - 1) for c in MEDIA_CHANNELS},
                "predicted_media_sales_lift_pct": 100 * (f(new) / f(cur) - 1),
                "guardrail": "each channel between -50% and +50% of current spend"}

    def _sales_forecast(self):
        return forecast_eval(self.ws.w.media, MEDIA_CHANNELS)

    def _lookalike_audience(self, size: int = 2000):
        tbl = self.ws.clv[0]
        seed = tbl.pred_revenue.sort_values(ascending=False).index[: len(tbl) // 10]
        frac = size / len(self.ws.w.prospects)
        sc = lookalike(self.ws.w.customers, seed, self.ws.w.prospects, top_frac=frac)
        sel = sc[sc.selected]
        return {"seed_customers": int(len(seed)), "audience_size": int(len(sel)), "top_signals": sc.attrs["top_signals"],
                "sample": sel.sort_values("score", ascending=False).prospect_id.head(10).tolist(),
                "audience_ids": sel.prospect_id.tolist()}

    def _recommend_products(self, customer_id: str, k: int = 5):
        recs = self.ws.itemcf.recommend(customer_id, k)
        p = self.ws.w.products.set_index("product_id")
        return {"customer_id": customer_id, "recommendations": [{"product_id": r, "category": p.loc[r, "category"]} for r in recs]}
