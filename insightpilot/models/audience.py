"""Lookalike audiences and product recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

CAT = ["age_band", "region", "device"]
NUM = ["engagement", "aff_electronics", "aff_fashion", "aff_home", "aff_beauty", "aff_grocery"]


def lookalike(customers: pd.DataFrame, seed_ids, prospects: pd.DataFrame, top_frac: float = 0.1) -> pd.DataFrame:
    """Seed (e.g. top-decile predicted CLV) vs all other customers -> score prospects."""
    y = customers.customer_id.isin(set(seed_ids)).astype(int)
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])
    model = make_pipeline(pre, LogisticRegression(max_iter=3000, C=1.0)).fit(customers[CAT + NUM], y)
    out = prospects[["prospect_id"]].copy()
    out["score"] = model.predict_proba(prospects[CAT + NUM])[:, 1]
    out["selected"] = out.score.rank(ascending=False, method="first") <= int(top_frac * len(out))
    coefs = dict(zip(model[0].get_feature_names_out(), model[-1].coef_[0]))
    out.attrs["top_signals"] = sorted(coefs, key=lambda k: -abs(coefs[k]))[:6]
    return out


def evaluate_lookalike(scored: pd.DataFrame, prospect_value: np.ndarray, top_frac: float = 0.1) -> dict:
    v = pd.Series(prospect_value, index=scored.index)
    truly_top = v.rank(ascending=False, method="first") <= int(top_frac * len(v))
    sel = scored.selected
    return {"audience_size": int(sel.sum()), "precision_at_top_decile": round(float(truly_top[sel].mean()), 4),
            "random_baseline": top_frac, "lift_vs_random": round(float(truly_top[sel].mean() / top_frac), 2),
            "avg_value_selected_vs_all": round(float(v[sel].mean() - v.mean()), 4)}


def rule_audience(prospects: pd.DataFrame, top_frac: float = 0.1) -> pd.Series:
    """What a marketer often does by hand: iOS users aged 25-44 (then fill to size at random)."""
    s = ((prospects.device == "ios") & prospects.age_band.isin(["25-34", "35-44"])).astype(float)
    s += np.random.default_rng(0).random(len(s)) * 0.5
    return s.rank(ascending=False, method="first") <= int(top_frac * len(s))


class ItemCF:
    """Item-item cosine collaborative filtering on purchase counts."""

    def fit(self, tx: pd.DataFrame):
        m = tx.pivot_table(index="customer_id", columns="product_id", values="amount", aggfunc="size", fill_value=0)
        self.items = list(m.columns)
        X = (m.to_numpy() > 0).astype(float)
        norms = np.linalg.norm(X, axis=0) + 1e-9
        self.sim = (X.T @ X) / np.outer(norms, norms)
        np.fill_diagonal(self.sim, 0)
        self.user = m
        self.pop = X.sum(0)
        return self

    def recommend(self, customer_id: str, k: int = 5, exclude_owned: bool = True) -> list[str]:
        if customer_id not in self.user.index:
            return [self.items[i] for i in np.argsort(-self.pop)[:k]]
        owned = (self.user.loc[customer_id].to_numpy() > 0).astype(float)
        score = self.sim @ owned + 1e-6 * self.pop
        if exclude_owned:
            score[owned > 0] = -np.inf
        return [self.items[i] for i in np.argsort(-score)[:k]]

    def popular(self, customer_id: str, k: int = 5) -> list[str]:
        score = self.pop.copy()
        if customer_id in self.user.index:
            score[self.user.loc[customer_id].to_numpy() > 0] = -np.inf
        return [self.items[i] for i in np.argsort(-score)[:k]]


def evaluate_recs(model: ItemCF, tx: pd.DataFrame, cal_end: float, k: int = 5, max_users: int = 2000) -> dict:
    """Hit rate@k on new-to-customer products bought in the holdout period."""
    cal = tx[tx.week < cal_end]
    hold = tx[tx.week >= cal_end]
    owned = cal.groupby("customer_id").product_id.apply(set)
    new = hold.groupby("customer_id").product_id.apply(set)
    users = [u for u in new.index if u in owned.index and len(new[u] - owned[u]) > 0][:max_users]
    hit_cf = np.mean([len(set(model.recommend(u, k)) & (new[u] - owned[u])) > 0 for u in users])
    hit_pop = np.mean([len(set(model.popular(u, k)) & (new[u] - owned[u])) > 0 for u in users])
    return {"users": len(users), f"hit_rate@{k}": {"item_cf": round(float(hit_cf), 4), "popularity": round(float(hit_pop), 4)}}
