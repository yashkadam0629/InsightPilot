"""Churn prediction and churn drivers.

Two questions that get confused in practice:
  1. "Who will churn?"            -> predictive model (gradient boosting), scored by AUC.
  2. "What drives churn?"         -> adjusted effects: a logistic model with value / tenure /
                                     recency controls, so that a complaint type that is merely
                                     common among low-value customers is not blamed.
A naive "churn rate with vs without a last-order complaint" table is reported next to it on purpose.
Complaint features come from the VoC model's *predicted* topics, not true labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

COMPLAINTS = ["delivery", "price", "quality", "support"]


def churn_frame(rfm: pd.DataFrame, customers: pd.DataFrame, scored_reviews: pd.DataFrame, holdout_orders: pd.Series,
                cal_end: float, clv: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per customer active before `cal_end`. `last_<topic>` = the customer left a negative
    review about <topic> for their most recent order (review within a week of it): the moment a
    bad experience can end a relationship. `complaints_<topic>` = all such reviews before cal_end."""
    rv = scored_reviews[(scored_reviews.week < cal_end) & (scored_reviews.sentiment == "negative")]
    comp = rv.pivot_table(index="customer_id", columns="topic", values="text", aggfunc="size", fill_value=0)
    last = rfm["last"]
    rv_last = rv[rv.week - rv.customer_id.map(last) <= 1.0]
    rv_last = rv_last[rv_last.week >= rv_last.customer_id.map(last)]
    comp_last = rv_last.pivot_table(index="customer_id", columns="topic", values="text", aggfunc="size", fill_value=0)
    df = rfm[["n_orders", "monetary", "recency_weeks", "T"]].copy()
    for c in COMPLAINTS:
        df[f"complaints_{c}"] = comp[c].reindex(df.index).fillna(0) if c in comp else 0.0
        df[f"last_{c}"] = ((comp_last[c].reindex(df.index).fillna(0) if c in comp_last else 0) > 0).astype(int)
    cu = customers.set_index("customer_id").reindex(df.index)
    df["engagement"] = cu.engagement
    for reg in sorted(cu.region.unique()):
        df[f"region_{reg}"] = (cu.region == reg).astype(int)
    if clv is not None:
        df["p_alive"] = clv.p_alive.reindex(df.index)
        df["pred_orders"] = clv.pred_orders.reindex(df.index)
    df["churned"] = (holdout_orders.reindex(df.index).fillna(0) == 0).astype(int)
    return df


def predict_churn(df: pd.DataFrame, seed: int = 0) -> dict:
    X = df.drop(columns=["churned"])
    y = df.churned
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=40,
                                        l2_regularization=1.0, random_state=seed).fit(Xtr, ytr)
    base = LogisticRegression(max_iter=2000).fit(StandardScaler().fit(Xtr[["recency_weeks"]]).transform(Xtr[["recency_weeks"]]), ytr)
    sc = StandardScaler().fit(Xtr[["recency_weeks"]])
    auc_gb = roc_auc_score(yte, gb.predict_proba(Xte)[:, 1])
    auc_rec = roc_auc_score(yte, base.predict_proba(sc.transform(Xte[["recency_weeks"]]))[:, 1])
    risk = pd.Series(gb.predict_proba(X)[:, 1], index=X.index, name="churn_risk")
    auc_bg = roc_auc_score(yte, -Xte["pred_orders"]) if "pred_orders" in Xte else None
    return {"auc": {"gradient_boosting": round(float(auc_gb), 4), "recency_only": round(float(auc_rec), 4),
                    "bgnbd_expected_orders_only": round(float(auc_bg), 4) if auc_bg is not None else None},
            "churn_rate": round(float(y.mean()), 4), "risk": risk}


def churn_drivers(df: pd.DataFrame) -> dict:
    naive = {}
    for c in COMPLAINTS:
        w, wo = df[df[f"last_{c}"] == 1].churned.mean(), df[df[f"last_{c}"] == 0].churned.mean()
        naive[c] = {"churn_with": round(float(w), 4), "churn_without": round(float(wo), 4), "ratio": round(float(w / wo), 3) if wo else None,
                    "customers_with": int(df[f"last_{c}"].sum())}
    # adjusted: logistic with controls. Complaint counts are scaled per order so frequent buyers
    # are not penalised for simply having more chances to complain.
    X = pd.DataFrame(index=df.index)
    for c in COMPLAINTS:
        X[f"last_{c}"] = df[f"last_{c}"]
    X["log_orders"] = np.log1p(df.n_orders)
    X["low_value"] = (df.monetary < df.monetary.median()).astype(int)
    X["log_monetary"] = np.log(df.monetary)
    X["recency_weeks"] = df.recency_weeks
    X["tenure_weeks"] = df["T"]
    X["engagement"] = df.engagement
    lr = LogisticRegression(max_iter=5000, C=10.0).fit(X, df.churned)
    coef = dict(zip(X.columns, lr.coef_[0]))
    # bootstrap CI for the complaint odds ratios
    r = np.random.default_rng(0)
    boots = {c: [] for c in COMPLAINTS}
    for _ in range(60):
        i = r.integers(0, len(X), len(X))
        b = LogisticRegression(max_iter=3000, C=10.0).fit(X.iloc[i], df.churned.iloc[i])
        for c in COMPLAINTS:
            boots[c].append(b.coef_[0][list(X.columns).index(f"last_{c}")])
    adjusted = {c: {"odds_ratio": round(float(np.exp(coef[f"last_{c}"])), 3),
                    "ci95": [round(float(np.exp(np.percentile(boots[c], 2.5))), 3), round(float(np.exp(np.percentile(boots[c], 97.5))), 3)]}
                for c in COMPLAINTS}
    drivers = [c for c in COMPLAINTS if adjusted[c]["ci95"][0] > 1.0]
    return {"naive": naive, "adjusted": adjusted, "drivers": sorted(drivers, key=lambda c: -adjusted[c]["odds_ratio"]),
            "not_drivers": [c for c in COMPLAINTS if c not in drivers]}
