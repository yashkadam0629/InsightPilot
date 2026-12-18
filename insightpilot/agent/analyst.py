"""Per-intent plans and answer composers.

A plan is the list of tool calls an analyst would make. A composer turns tool results into
  facts      the structured answer (what the benchmark scores), each fact cited to a tool
             call id + path, or derived from cited facts
  narrative  a short brief whose numbers all come from facts
  actions    recommended next steps
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..sim.world import JOURNEY_CHANNELS
from .paths import resolve


@dataclass
class Fact:
    key: str
    value: Any
    label: str
    call_id: str | None = None
    path: str | None = None
    derived_from: list[str] = field(default_factory=list)


@dataclass
class Answer:
    intent: str
    facts: dict[str, Fact]
    narrative: str
    actions: list[str]
    caveats: list[str] = field(default_factory=list)

    def value(self, key):
        return self.facts[key].value if key in self.facts else None


class Facts:
    def __init__(self, results):
        self.results, self.f = results, {}

    def cite(self, key, label, cid, path):
        self.f[key] = Fact(key, resolve(self.results[cid], path), label, cid, path)
        return self.f[key].value

    def derive(self, key, label, value, inputs):
        self.f[key] = Fact(key, value, label, derived_from=inputs)
        return value


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


PLANS = {
    "churn": [("churn_analysis", {})],
    "attribution": [("attribution", {})] + [("lift_test", {"channel": c}) for c in JOURNEY_CHANNELS],
    "mmm": [("mmm_roi", {})],
    "budget": [("mmm_roi", {}), ("budget_plan", {})],
    "forecast": [("sales_forecast", {})],
    "clv": [("clv_forecast", {"weeks": 26})],
    "voc": [("voc_insights", {})],
    "segments": [("segments", {})],
    "lookalike": [("lookalike_audience", {"size": 2000})],
    "recommend": [("recommend_products", {"customer_id": None, "k": 5})],
}


def compose(intent: str, calls: list[tuple[str, str, dict]]) -> Answer:
    """calls: [(call_id, tool, result)]"""
    results = {cid: res for cid, _, res in calls}
    by_tool = {}
    for cid, tool, res in calls:
        by_tool.setdefault(tool, []).append((cid, res))
    F = Facts(results)
    return globals()["_" + intent](F, by_tool)


def _churn(F, T):
    cid, r = T["churn_analysis"][0]
    rate = F.cite("churn_rate", "share of customers with no order in the last 26 weeks", cid, "churn_rate")
    auc = F.cite("auc", "churn model AUC (holdout)", cid, "auc.gradient_boosting")
    drivers = F.cite("drivers", "complaint types that raise churn after controls", cid, "drivers")
    F.cite("not_drivers", "complaint types with no adjusted effect", cid, "not_drivers")
    parts = []
    for d in drivers:
        orr = F.cite(f"or_{d}", f"adjusted odds ratio, {d} complaint on last order", cid, f"adjusted.{d}.odds_ratio")
        naive = F.cite(f"naive_{d}", f"churn rate after a {d} complaint", cid, f"naive.{d}.churn_with")
        parts.append(f"a {d} complaint on the last order multiplies the odds of churning by {orr:.2f} (churn {pct(naive)} after one)")
    hi = F.cite("high_risk", "customers with churn risk above 70%", cid, "high_risk_customers")
    nd = [c for c in r["not_drivers"]]
    nd_txt = ""
    if nd:
        ors = {c: F.cite(f"or_{c}", f"adjusted odds ratio, {c} complaint", cid, f"adjusted.{c}.odds_ratio") for c in nd}
        nd_txt = " Not drivers once value is controlled: " + ", ".join(f"{c} (odds ratio {ors[c]:.2f})" for c in nd) + "."
    txt = (f"{pct(rate)} of customers placed no order in the last 26 weeks. After controlling for value, tenure and recency, "
           + ("; ".join(parts) if parts else "no complaint type has a significant effect") + "." + nd_txt +
           f" The churn model (AUC {auc:.3f}) flags {hi} customers above 70% risk.")
    acts = [f"Fix the {d} experience first; it is where retention is actually lost." for d in drivers] + \
           [f"Run a win-back on the {hi} high-risk customers, starting with those whose last order had a complaint.",
            ] + (["Do not answer churn with blanket discounts: price complaints do not predict leaving once value is controlled."] if "price" in nd else [])
    return Answer("churn", F.f, txt, acts, ["Odds ratios are associations with controls, not experiments."])


def _attribution(F, T):
    cid, r = T["attribution"][0]
    lifts = {}
    for lcid, lr in T["lift_test"]:
        ch = lr["channel"]
        lifts[ch] = F.cite(f"lift_{ch}", f"incremental conversions from {ch} (holdout test)", lcid, "incremental_conversions")
    tot = sum(max(0, v) for v in lifts.values())
    share = {c: max(0, v) / tot for c, v in lifts.items()}
    lt = {c: F.cite(f"last_touch_{c}", f"last-touch credit share, {c}", cid, f"shares.last_touch.{c}") for c in JOURNEY_CHANNELS}
    sh = {c: F.cite(f"shapley_{c}", f"Shapley credit share, {c}", cid, f"shares.shapley.{c}") for c in JOURNEY_CHANNELS}
    for c in JOURNEY_CHANNELS:
        F.derive(f"incremental_share_{c}", f"share of measured incremental conversions, {c}", round(share[c], 4), [f"lift_{c}"])
    best = F.derive("most_valuable_channel", "channel with the most incremental conversions", max(share, key=share.get), [f"lift_{c}" for c in share])
    over = F.derive("most_overcredited_by_last_touch", "largest gap: last-touch credit minus incremental share",
                    max(share, key=lambda c: lt[c] - share[c]), [f"last_touch_{c}" for c in lt])
    under = F.derive("most_undercredited_by_last_touch", "largest gap: incremental share minus last-touch credit",
                     max(share, key=lambda c: share[c] - lt[c]), [f"last_touch_{c}" for c in lt])
    txt = (f"Last-touch gives {over} {pct(lt[over])} of the credit, but holdout tests attribute only {pct(share[over])} of incremental "
           f"conversions to it: it mostly captures people who already intended to buy. {under} is the most under-credited channel "
           f"({pct(lt[under])} last-touch vs {pct(share[under])} incremental). Shapley moves {over} to {pct(sh[over])}, better than "
           f"last-touch but still above the experiment. The most valuable channel is {best}.")
    acts = [f"Stop judging {over} on last-click conversions; bid on incremental value.",
            f"Protect {under} budgets: their effect shows up later in the journey under other channels' names.",
            "Keep a standing 10% holdout per channel and refresh these numbers each quarter."]
    return Answer("attribution", F.f, txt, acts, ["Data-driven attribution (Markov/Shapley) is still observational; the holdout tests are the reference."])


def _mmm(F, T):
    cid, r = T["mmm_roi"][0]
    rois = {c: F.cite(f"roi_{c}", f"ROI of {c} (sales per rupee)", cid, f"channels.{c}.roi") for c in r["channels"]}
    best = F.cite("best_roi_channel", "highest-ROI channel", cid, "best_roi_channel")
    worst = F.cite("worst_roi_channel", "lowest-ROI channel", cid, "worst_roi_channel")
    mape = F.cite("validation_mape", "model validation MAPE", cid, "validation_mape")
    ranked = sorted(rois, key=rois.get, reverse=True)
    txt = (f"Return per rupee: " + ", ".join(f"{c} {rois[c]:.2f}" for c in ranked) + f". {best} returns the most and {worst} the least"
           + (f" ({worst} returns less than it costs)" if rois[worst] < 1 else "") + f". The model is calibrated with geo-lift experiments for "
           + ", ".join(r["calibrated_with_experiments"]) + f" and validates at {pct(mape, 2)} MAPE.")
    acts = [f"Scale {best} carefully: check its saturation curve before doubling.", f"Test cutting {worst} in a geo holdout before cutting it everywhere."]
    return Answer("mmm", F.f, txt, acts, ["Channels without an experiment rely on the model alone; their ROI is less certain."])


def _budget(F, T):
    cid, r = T["budget_plan"][0]
    lift = F.cite("predicted_lift_pct", "predicted lift in media-driven sales", cid, "predicted_media_sales_lift_pct")
    changes = {c: F.cite(f"change_{c}", f"spend change for {c} (%)", cid, f"change_pct.{c}") for c in r["change_pct"]}
    F.cite("plan", "proposed weekly spend by channel", cid, "proposed")
    up = [c for c in changes if changes[c] > 1]
    down = [c for c in changes if changes[c] < -1]
    txt = ("Same weekly budget, reallocated: " + ", ".join(f"{c} {changes[c]:+.0f}%" for c in sorted(changes, key=changes.get, reverse=True))
           + f". Predicted media-driven sales lift: {lift:.1f}%. Each channel is kept within -50% to +50% of today's spend.")
    acts = [f"Move budget into {', '.join(up)} in two steps and read the effect before the second." if up else "Keep the current mix.",
            f"Cut {', '.join(down)} first in a few regions to confirm the curve." if down else ""]
    return Answer("budget", F.f, txt, [a for a in acts if a], ["The lift is a model prediction; validate with a holdout."])


def _forecast(F, T):
    cid, r = T["sales_forecast"][0]
    m = F.cite("mape", "MMM forecast MAPE on the last 13 weeks", cid, "mape.mmm")
    n = F.cite("naive_mape", "seasonal-naive forecast MAPE", cid, "mape.seasonal_naive")
    F.cite("forecast", "13-week sales forecast", cid, "forecast")
    txt = f"Backtest on the last 13 weeks: the media-mix forecast misses by {pct(m)} on average, against {pct(n)} for a seasonal-naive forecast."
    return Answer("forecast", F.f, txt, ["Use the MMM forecast for planning and refresh it when the spend plan changes."])


def _clv(F, T):
    cid, r = T["clv_forecast"][0]
    o = F.cite("expected_orders", "expected orders next 26 weeks", cid, "expected_orders")
    rev = F.cite("expected_revenue", "expected revenue next 26 weeks (₹)", cid, "expected_revenue")
    act = F.cite("expected_active", "expected active customers", cid, "expected_active_customers")
    top = F.cite("top_decile_share", "revenue share of the top 10% customers", cid, "top_decile_revenue_share")
    txt = (f"Existing customers are expected to place {o:,.0f} orders worth ₹{rev:,.0f} over the next 26 weeks. About {act:,.0f} customers "
           f"are still active, and the top 10% will bring {pct(top)} of that revenue.")
    return Answer("clv", F.f, txt, ["Use predicted CLV, not past spend, to set acquisition and retention budgets per customer.",
                                    "Seed lookalike audiences with the top CLV decile."])


def _voc(F, T):
    cid, r = T["voc_insights"][0]
    neg = F.cite("negative_share", "share of reviews that are negative", cid, "negative_share")
    top = F.cite("top_complaint_topic", "most common complaint topic", cid, "top_complaint_topic")
    reg = F.cite("worst_delivery_region", "region with the most negative delivery reviews", cid, "worst_delivery_region")
    regv = F.cite("worst_delivery_neg", "negative share of delivery reviews there", cid, f"delivery_neg_share_by_region.{reg}")
    acc = F.cite("sentiment_accuracy", "sentiment model accuracy on held-out labelled reviews", cid, "model_metrics.sentiment_accuracy.model")
    lex = F.cite("lexicon_accuracy", "keyword-lexicon accuracy on the same reviews", cid, "model_metrics.sentiment_accuracy.lexicon")
    txt = (f"{pct(neg)} of reviews are negative; the most common complaint is {top}. {reg} stands out: {pct(regv)} of its delivery "
           f"reviews are negative. Sentiment is classified at {pct(acc)} accuracy (keyword rules: {pct(lex)}), including Hinglish, emojis and sarcasm.")
    return Answer("voc", F.f, txt, [f"Audit the courier partner in {reg}.", f"Route {top} complaints to an owner with a weekly target."])


def _segments(F, T):
    cid, r = T["segments"][0]
    segs = {s["segment"]: i for i, s in enumerate(r["segments"])}
    ch = F.cite("champions", "Champions customers", cid, f"segments[{segs['Champions']}].customers")
    chs = F.cite("champions_share", "Champions revenue share", cid, f"segments[{segs['Champions']}].revenue_share")
    ar = F.cite("at_risk", "At Risk customers", cid, f"segments[{segs['At Risk']}].customers")
    ars = F.cite("at_risk_share", "At Risk revenue share", cid, f"segments[{segs['At Risk']}].revenue_share")
    txt = (f"{ch:,} Champions bring {pct(chs)} of revenue. {ar:,} customers are At Risk (frequent buyers gone quiet) and hold "
           f"{pct(ars)} of historical revenue: the win-back priority.")
    return Answer("segments", F.f, txt, [f"Win-back for the {ar:,} At Risk customers.", "Use Champions as the lookalike seed."])


def _lookalike(F, T):
    cid, r = T["lookalike_audience"][0]
    n = F.cite("audience_size", "prospects selected", cid, "audience_size")
    F.cite("audience_ids", "selected prospect ids", cid, "audience_ids")
    s = F.cite("seed", "seed customers (top-decile predicted CLV)", cid, "seed_customers")
    txt = f"Selected {n:,} prospects most similar to our {s} highest predicted-CLV customers."
    return Answer("lookalike", F.f, txt, ["Launch to this audience with a 10% random holdout to measure lift."])


def _recommend(F, T):
    cid, r = T["recommend_products"][0]
    recs = F.cite("recommendations", "recommended products", cid, "recommendations")
    who = F.cite("customer_id", "customer", cid, "customer_id")
    txt = f"For {who}: " + ", ".join(f"{x['product_id']} ({x['category']})" for x in recs) + "."
    return Answer("recommend", F.f, txt, ["Show in the next email and on-site carousel; measure click-through against popular items."])
