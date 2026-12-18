"""Customer lifetime value: BG/NBD (purchase count + dropout) and Gamma-Gamma (order value),
fitted by maximum likelihood with scipy. Implemented from Fader, Hardie & Lee (2005) and
Fader & Hardie (2013) rather than a library, so every step is inspectable."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1


class BGNBD:
    def fit(self, x, t_x, T):
        x, t_x, T = map(lambda a: np.asarray(a, float), (x, t_x, T))

        def nll(lp):
            r, alpha, a, b = np.exp(lp)
            A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
            A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
            A3 = -(r + x) * np.log(alpha + T)
            with np.errstate(divide="ignore", invalid="ignore"):
                A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + t_x), -np.inf)
            return -(A1 + A2 + np.logaddexp(A3, A4)).sum()

        res = minimize(nll, np.log([0.5, 5.0, 1.0, 10.0]), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
        self.r, self.alpha, self.a, self.b = np.exp(res.x)
        self.ll = -res.fun
        return self

    def _odds_dead(self, x, t_x, T):
        r, al, a, b = self.r, self.alpha, self.a, self.b
        return np.where(x > 0, a / np.maximum(b + x - 1, 1e-12) * ((al + T) / (al + t_x)) ** (r + x), 0.0)

    def p_alive(self, x, t_x, T):
        x, t_x, T = map(lambda v: np.asarray(v, float), (x, t_x, T))
        return 1 / (1 + self._odds_dead(x, t_x, T))

    def expected(self, t, x, t_x, T):
        """Expected purchases in (T, T + t]."""
        x, t_x, T = map(lambda v: np.asarray(v, float), (x, t_x, T))
        r, al, a, b = self.r, self.alpha, self.a, self.b
        z = t / (al + T + t)
        num = (a + b + x - 1) / (a - 1) * (1 - ((al + T) / (al + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
        return num / (1 + self._odds_dead(x, t_x, T))

    def params(self):
        return {k: round(float(v), 4) for k, v in (("r", self.r), ("alpha", self.alpha), ("a", self.a), ("b", self.b))}


class GammaGamma:
    def fit(self, frequency, monetary):
        f, m = np.asarray(frequency, float), np.asarray(monetary, float)
        keep = f > 0
        f, m = f[keep], m[keep]

        def nll(lp):
            p, q, g = np.exp(lp)
            ll = (gammaln(p * f + q) - gammaln(p * f) - gammaln(q) + q * np.log(g) + (p * f - 1) * np.log(m)
                  + (p * f) * np.log(f) - (p * f + q) * np.log(g + m * f))
            return -ll.sum()

        res = minimize(nll, np.log([2.0, 3.0, 500.0]), method="Nelder-Mead", options={"maxiter": 4000})
        self.p, self.q, self.g = np.exp(res.x)
        return self

    def expected_value(self, frequency, monetary):
        f, m = np.asarray(frequency, float), np.asarray(monetary, float)
        pop = self.p * self.g / (self.q - 1)
        cond = (self.g + m * f) * self.p / (self.p * f + self.q - 1)
        return np.where(f > 0, cond, pop)


def clv_table(rfm: pd.DataFrame, horizon_weeks: float = 26, margin: float = 0.3) -> tuple[pd.DataFrame, dict]:
    """Predicted purchases, P(alive), expected order value and margin CLV for the next horizon."""
    bg = BGNBD().fit(rfm.x, rfm.t_x, rfm["T"])
    gg = GammaGamma().fit(rfm.n_orders, rfm.monetary)
    out = pd.DataFrame(index=rfm.index)
    out["pred_orders"] = bg.expected(horizon_weeks, rfm.x, rfm.t_x, rfm["T"])
    out["p_alive"] = bg.p_alive(rfm.x, rfm.t_x, rfm["T"])
    out["exp_order_value"] = gg.expected_value(rfm.n_orders, rfm.monetary)
    out["pred_revenue"] = out.pred_orders * out.exp_order_value
    out["clv_margin"] = out.pred_revenue * margin
    # naive baseline: historical purchase rate times horizon, no dropout
    out["naive_orders"] = rfm.n_orders / np.maximum(rfm["T"], 1) * horizon_weeks
    out["naive_revenue"] = out.naive_orders * rfm.monetary
    return out, {"bgnbd": bg.params(), "gamma_gamma": {"p": round(float(gg.p), 3), "q": round(float(gg.q), 3), "gamma": round(float(gg.g), 2)}}


def evaluate_clv(clv: pd.DataFrame, actual_orders: pd.Series, actual_rev: pd.Series) -> dict:
    a_o, a_r = actual_orders.reindex(clv.index).fillna(0), actual_rev.reindex(clv.index).fillna(0)

    def capture(score):
        top = score.rank(ascending=False, method="first") <= max(1, int(0.1 * len(score)))
        return float(a_r[top].sum() / a_r.sum())

    return {
        "customers": int(len(clv)),
        "mae_orders": {"bgnbd": round(float((clv.pred_orders - a_o).abs().mean()), 4),
                       "naive": round(float((clv.naive_orders - a_o).abs().mean()), 4)},
        "total_orders": {"actual": int(a_o.sum()), "bgnbd": round(float(clv.pred_orders.sum()), 1),
                         "naive": round(float(clv.naive_orders.sum()), 1)},
        "top10_revenue_capture": {"bgnbd": round(capture(clv.pred_revenue), 4), "naive": round(capture(clv.naive_revenue), 4)},
    }
