"""RFM features at the calibration cut-off, RFM scores and rule-based segments."""
from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_ACTIONS = {
    "Champions": "reward and use as seed for lookalike audiences",
    "Loyal": "cross-sell into a second category, loyalty perks",
    "Potential Loyalists": "nudge to a second and third order with a time-boxed offer",
    "New": "onboarding journey; fix first-delivery experience",
    "At Risk": "win-back now: personal outreach, resolve open complaints",
    "Hibernating": "low-cost reactivation only; suppress from paid media",
}


def rfm_table(tx: pd.DataFrame, cal_end: float) -> pd.DataFrame:
    """One row per customer with BG/NBD-style summary: x (repeat purchases), t_x (time of last
    purchase since first), T (age at cal_end), monetary (avg order value), plus recency in weeks."""
    cal = tx[tx.week < cal_end]
    g = cal.groupby("customer_id")
    first, last = g.week.min(), g.week.max()
    out = pd.DataFrame({"n_orders": g.size(), "first": first, "last": last, "revenue": g.amount.sum(),
                        "monetary": g.amount.mean()})
    out["x"] = out.n_orders - 1
    out["t_x"] = out["last"] - out["first"]
    out["T"] = cal_end - out["first"]
    out["recency_weeks"] = cal_end - out["last"]
    return out


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    s = rfm.copy()
    s["R"] = pd.qcut(-s.recency_weeks.rank(method="first"), 5, labels=False) + 1      # recent -> 5
    s["F"] = pd.qcut(s.n_orders.rank(method="first"), 5, labels=False) + 1
    s["M"] = pd.qcut(s.monetary.rank(method="first"), 5, labels=False) + 1
    s["segment"] = [_segment(r, f) for r, f in zip(s.R, s.F)]
    return s


def _segment(r, f):
    if r >= 4 and f >= 4:
        return "Champions"
    if f >= 4:
        return "Loyal" if r >= 3 else "At Risk"
    if r >= 4 and f <= 1:
        return "New"
    if r >= 3:
        return "Potential Loyalists"
    if f >= 3:
        return "At Risk"
    return "Hibernating"


def segment_summary(scored: pd.DataFrame, holdout_rev: pd.Series | None = None) -> pd.DataFrame:
    agg = {"customers": ("R", "size"), "avg_orders": ("n_orders", "mean"), "avg_order_value": ("monetary", "mean"),
           "avg_recency_weeks": ("recency_weeks", "mean"), "revenue": ("revenue", "sum")}
    t = scored.groupby("segment").agg(**agg)
    t["revenue_share"] = t.revenue / t.revenue.sum()
    if holdout_rev is not None:
        t["next_6m_revenue_per_customer"] = holdout_rev.reindex(scored.index).groupby(scored.segment).mean()
    t["action"] = [SEGMENT_ACTIONS[s] for s in t.index]
    return t.sort_values("revenue", ascending=False).round(2)
