"""A simulated customer data platform (CDP) with planted ground truth.

Everything a marketing-analytics team works with is generated from known mechanisms, so
every model and every answer the analyst agent gives can be scored:

  customers      profile features + latent value; region "Kolkata" has an unreliable courier
  transactions   BG/NBD-style buying: Poisson purchasing while alive, dropout after a purchase.
                 Dropout is raised by delivery failures (x4) and support failures (x3).
                 Price complaints do NOT cause churn, but they are commoner among low-value
                 customers, who also churn more: a planted spurious correlation.
  reviews        free text (templates + emojis + Hinglish + typos + some sarcasm) with true
                 topic and sentiment labels
  journeys       multi-touch paths for prospects; high-intent users search the brand at the
                 end, so last-touch over-credits Search; true incremental effects are known
  media          156 weeks of spend and sales: adstock + Hill saturation per channel; Search
                 spend follows seasonal demand (confounding for naive regressions)
  prospects      lookalike targets with a latent value driven by the same features
  products       30 products in 5 categories; customers have category affinities

`truth` holds everything an evaluator needs and the agent never sees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REGIONS = ["Mumbai", "Delhi", "Bengaluru", "Pune", "Kolkata"]
BAD_COURIER_REGION = "Kolkata"
CATEGORIES = ["Electronics", "Fashion", "Home", "Beauty", "Grocery"]
JOURNEY_CHANNELS = ["Search", "Social", "Display", "Email", "Affiliate"]
MEDIA_CHANNELS = ["TV", "Search", "Social", "Display", "Influencer"]
CAL_END, HORIZON = 78.0, 104.0          # weeks: calibration [0, 78), holdout [78, 104)


@dataclass
class World:
    seed: int
    customers: pd.DataFrame
    transactions: pd.DataFrame
    reviews: pd.DataFrame
    journeys: pd.DataFrame
    media: pd.DataFrame
    prospects: pd.DataFrame
    products: pd.DataFrame
    truth: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------- reviews text
_T = {
    ("delivery", "negative"): ["delivery was {late} days late", "order reached after {late} days, very poor courier",
                               "package came damaged and late", "delivery bahut late thi, {late} din lag gaye",
                               "courier never called, had to chase the parcel", "still waiting for my parcel 😡"],
    ("delivery", "positive"): ["super fast delivery, came next day", "delivered before time 👍", "quick delivery and well packed"],
    ("price", "negative"): ["too expensive for what you get", "price is higher than other sites", "overpriced, found it cheaper elsewhere",
                            "itna mehenga? not worth it", "prices went up again 😒"],
    ("price", "positive"): ["great value for money", "paisa vasool deal", "good discount, cheaper than market"],
    ("quality", "negative"): ["product quality is poor, broke in a week", "material feels cheap", "colour faded after one wash",
                              "not as shown in the pictures"],
    ("quality", "positive"): ["excellent quality, feels premium", "product is exactly as described ❤️", "build quality is solid",
                              "bahut accha product hai"],
    ("support", "negative"): ["customer care never replied to my complaint", "support kept me on hold for an hour",
                              "refund still not processed after 3 weeks", "chat agent was rude and unhelpful"],
    ("support", "positive"): ["support solved my issue quickly", "very helpful customer care team 🙏", "easy return, refund in 2 days"],
    ("general", "positive"): ["love shopping here", "will buy again 😊", "happy with the purchase", "great experience overall"],
    ("general", "neutral"): ["it is okay", "average experience", "product is fine, nothing special", "ok ok"],
}
_SARCASM = {"delivery": "great, only {late} days late 🙄", "support": "wow, amazing support, 5 emails and no reply 🙄",
            "price": "sure, pay double the market price, why not 🙄"}
_OPEN = ["", "", "", "honestly ", "overall ", "tbh ", "update: ", "2nd order. ", "ordered for my mom, "]
_SYN = {"delivery": ["delivery", "shipping", "dispatch"], "courier": ["courier", "delivery guy", "logistics partner"],
        "product": ["product", "item", "thing"], "quality": ["quality", "finish", "build"],
        "support": ["support", "customer care", "helpdesk"], "price": ["price", "cost", "pricing"],
        "great": ["great", "awesome", "fantastic", "superb"], "poor": ["poor", "bad", "terrible", "pathetic"]}
_FILLER_POS = ["the {product} is nice", "{quality} is decent", "packaging was neat", "app is easy to use"]
_FILLER_NEG = ["{price} is a bit high", "packaging could be better", "app is a bit slow"]


def _syn(r, s):
    for k, opts in _SYN.items():
        s = s.replace(k, opts[int(r.integers(len(opts)))], 1) if k in s and r.random() < 0.5 else s
    return s


def _typo(r, s):
    if len(s) > 12 and r.random() < 0.15:
        i = r.integers(1, len(s) - 1)
        s = s[:i] + s[i + 1:]
    return s


def _review_text(r, topic, sentiment):
    if sentiment == "negative" and topic in _SARCASM and r.random() < 0.08:
        s = _SARCASM[topic]
    else:
        s = r.choice(_T[(topic, sentiment)])
    s = _syn(r, s.format(late=int(r.integers(4, 12))))
    # mixed reviews: the primary complaint/praise plus a secondary remark of the other polarity
    if r.random() < 0.3:
        extra = r.choice(_FILLER_POS if sentiment == "negative" else _FILLER_NEG)
        extra = _syn(r, extra.format(product="product", quality="quality", price="price"))
        s = f"{extra} but {s}" if r.random() < 0.5 else f"{s}, though {extra}"
    s = r.choice(_OPEN) + s
    if r.random() < 0.3:
        s = s.capitalize()
    return _typo(r, s)


def _sig(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------------------- build
def build_world(seed: int = 0, n_customers: int = 6000, n_journeys: int = 40000, n_prospects: int = 20000) -> World:
    r = np.random.default_rng(seed)
    truth: dict = {"cal_end": CAL_END, "horizon": HORIZON}

    # ------------------------------------------------ customer features and latent value
    n = n_customers
    age = r.choice(["18-24", "25-34", "35-44", "45+"], n, p=[0.22, 0.38, 0.25, 0.15])
    region = r.choice(REGIONS, n, p=[0.28, 0.24, 0.2, 0.14, 0.14])
    device = r.choice(["android", "ios", "web"], n, p=[0.55, 0.25, 0.2])
    interest = r.dirichlet(np.ones(len(CATEGORIES)) * 0.6, n)
    engagement = r.gamma(2.0, 1.0, n)
    W_AGE = {"18-24": -0.4, "25-34": 0.3, "35-44": 0.5, "45+": 0.1}
    W_DEV = {"android": -0.1, "ios": 0.45, "web": 0.0}
    v = (np.vectorize(W_AGE.get)(age) + np.vectorize(W_DEV.get)(device) + 0.35 * np.log1p(engagement)
         + 0.8 * interest[:, 0] + 0.4 * interest[:, 2] + r.normal(0, 0.45, n))          # latent value
    lam = r.gamma(1.2, 0.13, n) * np.exp(0.45 * (v - v.mean()))                           # purchases / week while alive
    mean_spend = 900 * np.exp(0.5 * (v - v.mean()) + r.normal(0, 0.35, n))                # ₹ per order
    low_value = mean_spend < np.median(mean_spend)
    base_p = r.beta(1.2, 16, n) * np.where(low_value, 1.6, 1.0)                           # dropout per purchase
    join = r.uniform(0, 72, n)
    p_deliv = np.where(region == BAD_COURIER_REGION, 0.22, 0.05)
    p_support = 0.04
    p_price_complaint = np.where(low_value, 0.16, 0.05)
    cid = np.array([f"C{i:05d}" for i in range(n)])

    # products
    prods = []
    for k, cat in enumerate(CATEGORIES):
        for j in range(6):
            prods.append((f"P{k}{j}", cat, round(float(r.uniform(200, 4000)), 0)))
    products = pd.DataFrame(prods, columns=["product_id", "category", "list_price"])
    pop = 1 / np.arange(1, 7) ** 1.1
    pop /= pop.sum()

    tx_rows, rv_rows = [], []
    deliv_fail = np.zeros(n, int)
    supp_fail = np.zeros(n, int)
    for i in range(n):
        t, alive = join[i], True
        while alive and t < HORIZON:
            cat = r.choice(len(CATEGORIES), p=interest[i])
            prod = f"P{cat}{r.choice(6, p=pop)}"
            amount = float(r.gamma(6, mean_spend[i] / 6))
            d_fail = r.random() < p_deliv[i]
            s_fail = r.random() < p_support
            tx_rows.append((cid[i], round(t, 3), round(amount, 2), prod, CATEGORIES[cat]))
            if t < CAL_END:
                deliv_fail[i] += d_fail
                supp_fail[i] += s_fail
            if r.random() < 0.3:                                     # leaves a review
                if d_fail:
                    topic, sent = "delivery", "negative"
                elif s_fail:
                    topic, sent = "support", "negative"
                elif r.random() < p_price_complaint[i]:
                    topic, sent = "price", "negative"
                else:
                    topic = r.choice(["delivery", "price", "quality", "quality", "support", "general", "general"])
                    sent = "neutral" if topic == "general" and r.random() < 0.3 else (
                        "negative" if topic == "quality" and r.random() < 0.3 else "positive")
                    if topic == "general" and sent == "negative":
                        sent = "neutral"
                rv_rows.append((cid[i], round(t + r.uniform(0.1, 1.0), 3), _review_text(r, topic, sent), topic, sent))
            p = base_p[i] * (4.0 if d_fail else 1.0) * (3.0 if s_fail else 1.0)
            if r.random() < min(p, 0.95):
                alive = False
                break
            t += r.exponential(1 / lam[i])
    tx = pd.DataFrame(tx_rows, columns=["customer_id", "week", "amount", "product_id", "category"])
    rv = pd.DataFrame(rv_rows, columns=["customer_id", "week", "text", "topic", "sentiment"])
    rv = rv[rv.week < HORIZON].reset_index(drop=True)
    rv["review_id"] = [f"R{i:06d}" for i in range(len(rv))]
    truth["review_true_topic"], truth["review_true_sentiment"] = rv.topic.to_numpy().copy(), rv.sentiment.to_numpy().copy()
    noisy = r.random(len(rv)) < 0.04                      # annotators disagree on ~4% of reviews
    rv.loc[noisy, "topic"] = r.choice(["delivery", "price", "quality", "support", "general"], noisy.sum())
    noisy = r.random(len(rv)) < 0.04
    rv.loc[noisy, "sentiment"] = r.choice(["negative", "neutral", "positive"], noisy.sum())

    customers = pd.DataFrame({"customer_id": cid, "age_band": age, "region": region, "device": device,
                              "engagement": engagement.round(3), "signup_week": join.round(3)})
    for k, cat in enumerate(CATEGORIES):
        customers[f"aff_{cat.lower()}"] = interest[:, k].round(4)

    hold = tx[tx.week >= CAL_END].groupby("customer_id").agg(n=("amount", "size"), rev=("amount", "sum"))
    truth["holdout_tx"] = hold["n"].reindex(cid, fill_value=0).to_numpy()
    truth["holdout_rev"] = hold["rev"].reindex(cid, fill_value=0.0).to_numpy()
    truth["latent_value"] = v
    truth["lambda"], truth["base_p"], truth["mean_spend"] = lam, base_p, mean_spend
    truth["churn_multipliers"] = {"delivery": 4.0, "support": 3.0, "price": 1.0}
    truth["churn_drivers"] = ["delivery", "support"]
    truth["not_churn_driver"] = "price"
    truth["bad_courier_region"] = BAD_COURIER_REGION
    truth["delivery_fail_rate"] = {g: (0.22 if g == BAD_COURIER_REGION else 0.05) for g in REGIONS}

    # ------------------------------------------------ journeys (attribution)
    m = n_journeys
    intent = r.random(m) < 0.25
    k_touch = r.integers(1, 6, m)
    EFF = {"Search": 0.15, "Social": 0.45, "Display": 0.55, "Email": 0.35, "Affiliate": 0.05}
    early = np.array([0.12, 0.33, 0.38, 0.07, 0.10])
    late = np.array([0.38, 0.12, 0.10, 0.25, 0.15])
    paths, sets = [], []
    for u in range(m):
        seq = []
        for j in range(k_touch[u]):
            w = j / max(1, k_touch[u] - 1)
            pr = (1 - w) * early + w * late
            seq.append(JOURNEY_CHANNELS[r.choice(5, p=pr / pr.sum())])
        if intent[u] and r.random() < 0.8:
            seq.append("Search")
        paths.append(seq)
        sets.append(set(seq))
    base_logit = -3.0 + 1.7 * intent + 0.05 * np.array([len(p) for p in paths])

    def conv_prob(remove=None):
        eff = np.array([sum(EFF[c] for c in s if c != remove) for s in sets])
        return _sig(base_logit + eff)

    p0 = conv_prob()
    converted = r.random(m) < p0
    journeys = pd.DataFrame({"user_id": [f"U{u:06d}" for u in range(m)], "path": [">".join(p) for p in paths],
                             "converted": converted.astype(int)})
    inc = {c: float((p0 - conv_prob(c)).sum()) for c in JOURNEY_CHANNELS}
    tot = sum(inc.values())
    truth["attribution_true_share"] = {c: inc[c] / tot for c in JOURNEY_CHANNELS}
    truth["attribution_effects"] = EFF
    truth["_journey_sets"] = sets
    truth["_journey_base_logit"] = base_logit

    # ------------------------------------------------ media mix
    W = 156
    wk = np.arange(W)
    season = 1 + 0.18 * np.sin(2 * np.pi * (wk - 10) / 52) + 0.22 * np.isin(wk % 52, [42, 43, 44, 45, 46])   # festive peak
    trend = 1 + 0.002 * wk
    promo = (r.random(W) < 0.12).astype(int)
    spend = {}
    spend["TV"] = np.where((wk // 6) % 3 == 0, r.uniform(9e5, 1.3e6, W), 0.0)                         # flighting
    spend["Search"] = 3.0e5 * season * r.uniform(0.65, 1.35, W)                                          # follows demand
    spend["Social"] = r.uniform(0.8e5, 4.4e5, W)
    spend["Display"] = r.uniform(0.8e5, 2.4e5, W)
    spend["Influencer"] = np.where(r.random(W) < 0.25, r.uniform(2e5, 6e5, W), 0.0)
    P = {"TV": (0.6, 1.4e6, 3.2e6), "Search": (0.1, 4.0e5, 1.0e6), "Social": (0.35, 3.0e5, 1.4e6),
         "Display": (0.25, 3.0e5, 0.35e6), "Influencer": (0.4, 3.5e5, 1.1e6)}     # decay, half-saturation, max effect (₹)
    contrib = {}
    for c in MEDIA_CHANNELS:
        th, K, beta = P[c]
        contrib[c] = beta * hill(adstock(spend[c], th), K)
    base = 6.0e6 * season * trend * (1 + 0.08 * promo)
    sales = base + sum(contrib.values()) + r.normal(0, 1.5e5, W)
    media = pd.DataFrame({"week": wk, "sales": sales.round(0), "promo": promo, **{f"spend_{c}": spend[c].round(0) for c in MEDIA_CHANNELS}})
    truth["media_params"] = P
    truth["media_roi"] = {c: float(contrib[c].sum() / spend[c].sum()) for c in MEDIA_CHANNELS}
    truth["media_contrib"] = {c: float(contrib[c].sum()) for c in MEDIA_CHANNELS}

    # ------------------------------------------------ prospects (lookalike)
    q = n_prospects
    page = r.choice(["18-24", "25-34", "35-44", "45+"], q, p=[0.25, 0.35, 0.25, 0.15])
    pdev = r.choice(["android", "ios", "web"], q, p=[0.55, 0.25, 0.2])
    preg = r.choice(REGIONS, q)
    pint = r.dirichlet(np.ones(len(CATEGORIES)) * 0.6, q)
    peng = r.gamma(2.0, 1.0, q)
    pv = (np.vectorize(W_AGE.get)(page) + np.vectorize(W_DEV.get)(pdev) + 0.35 * np.log1p(peng)
          + 0.8 * pint[:, 0] + 0.4 * pint[:, 2] + r.normal(0, 0.45, q))
    prospects = pd.DataFrame({"prospect_id": [f"X{i:05d}" for i in range(q)], "age_band": page, "region": preg,
                              "device": pdev, "engagement": peng.round(3)})
    for k, cat in enumerate(CATEGORIES):
        prospects[f"aff_{cat.lower()}"] = pint[:, k].round(4)
    truth["prospect_value"] = pv
    return World(seed, customers, tx, rv, journeys, media, prospects, products, truth)


def adstock(x, theta):
    out = np.zeros_like(x, dtype=float)
    acc = 0.0
    for i, v in enumerate(x):
        acc = v + theta * acc
        out[i] = acc
    return out


def hill(x, K, s=1.0):
    x = np.maximum(x, 0)
    return x ** s / (x ** s + K ** s)


def journey_lift_test(world: World, channel: str, holdout_frac: float = 0.1, seed: int = 0) -> dict:
    """Simulated conversion-lift experiment: a random holdout never sees `channel`.
    Returns the measured incremental conversions per exposed user (what a real geo/user
    holdout test would give), with noise from the finite sample."""
    r = np.random.default_rng(seed + 7919)
    sets, bl = world.truth["_journey_sets"], world.truth["_journey_base_logit"]
    EFF = world.truth["attribution_effects"]
    exposed = np.array([channel in s for s in sets])
    idx = np.where(exposed)[0]
    hold = r.random(len(idx)) < holdout_frac
    eff_full = np.array([sum(EFF[c] for c in sets[i]) for i in idx])
    eff_wo = eff_full - EFF[channel]
    p_test, p_hold = _sig(bl[idx] + eff_full), _sig(bl[idx] + eff_wo)
    conv_test = r.random(len(idx)) < p_test
    conv_hold = r.random(len(idx)) < p_hold
    rt, rh = conv_test[~hold].mean(), conv_hold[hold].mean()
    se = np.sqrt(rt * (1 - rt) / max(1, (~hold).sum()) + rh * (1 - rh) / max(1, hold.sum()))
    return {"channel": channel, "exposed_users": int(len(idx)), "holdout_users": int(hold.sum()),
            "conv_rate_test": round(float(rt), 5), "conv_rate_holdout": round(float(rh), 5),
            "lift_per_user": round(float(rt - rh), 5), "lift_ci95": [round(float(rt - rh - 1.96 * se), 5), round(float(rt - rh + 1.96 * se), 5)],
            "incremental_conversions": round(float((rt - rh) * len(idx)), 1)}


def geo_lift_experiment(world: World, channel: str, seed: int = 0) -> dict:
    """Simulated geo-holdout test for a media channel: spend is paused in matched holdout
    regions for 6 weeks. Returns an ROI estimate with sampling noise (sd ~ 20% of truth)
    and a 95% interval, like a real incrementality study."""
    r = np.random.default_rng(seed * 31 + MEDIA_CHANNELS.index(channel))
    true = world.truth["media_roi"][channel]
    sd = 0.2 * true
    est = float(true + r.normal(0, sd))
    return {"channel": channel, "roi_estimate": round(est, 3), "roi_sd": round(sd, 3),
            "ci95": [round(est - 1.96 * sd, 3), round(est + 1.96 * sd, 3)], "design": "geo holdout, 6 weeks, matched regions"}
