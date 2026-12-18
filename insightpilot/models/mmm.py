"""Marketing mix model: geometric adstock + Hill saturation per channel, trend, Fourier
seasonality and promo controls; media coefficients constrained non-negative. Hyper-parameters
(decay, half-saturation) are searched by coordinate descent on a time-ordered validation
split. Also: a naive OLS-on-raw-spend baseline, an out-of-sample forecast, and a budget
optimiser that reallocates a fixed weekly budget by fitted marginal response."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from ..sim.world import adstock, hill

THETAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
K_MULT = [0.5, 1.0, 1.5, 2.0, 3.0]


def _controls(weeks, promo):
    w = np.asarray(weeks, float)
    cols = [np.ones_like(w), w / 100.0, promo]
    for k in (1, 2):
        cols += [np.sin(2 * np.pi * k * w / 52), np.cos(2 * np.pi * k * w / 52)]
    festive = np.isin(w.astype(int) % 52, [42, 43, 44, 45, 46]).astype(float)
    cols.append(festive)
    return np.column_stack(cols)


class MMM:
    def __init__(self, channels, priors: dict[str, tuple[float, float]] | None = None, sigma: float | None = None):
        """priors: {channel: (roi_estimate, roi_std)} from lift experiments; acts as a Gaussian
        prior on that channel's coefficient (ridge towards the experiment), the way Meridian /
        Robyn calibrate an MMM. sigma: residual std used to weigh the prior against the data."""
        self.channels = channels
        self.priors = priors or {}
        self.sigma = sigma

    def _design(self, df, params):
        media = [hill(adstock(df[f"spend_{c}"].to_numpy(float), params[c][0]), params[c][1]) for c in self.channels]
        return np.column_stack([_controls(df.week, df.promo.to_numpy(float))] + [np.column_stack(media)])

    def _solve(self, X, y, spend_df=None):
        nc = X.shape[1] - len(self.channels)
        if self.priors and spend_df is not None:
            rows, ys = [], []
            sigma = self.sigma or float(np.std(y) * 0.05)
            for c, (roi, sd) in self.priors.items():
                j = nc + self.channels.index(c)
                H = X[:, j].sum()
                spend = spend_df[f"spend_{c}"].sum()
                if H <= 0:
                    continue
                target, sd_beta = roi * spend / H, max(sd, 1e-6) * spend / H     # ROI -> coefficient units
                w = sigma / sd_beta
                r = np.zeros(X.shape[1])
                r[j] = w
                rows.append(r)
                ys.append(w * target)
            if rows:
                X, y = np.vstack([X, rows]), np.r_[y, ys]
        lb = np.r_[np.full(nc, -np.inf), np.zeros(len(self.channels))]
        scale = np.maximum(np.abs(X).max(0), 1e-9)
        res = lsq_linear(X / scale, y, bounds=(lb, np.full(X.shape[1], np.inf)))
        return res.x / scale

    def fit(self, df: pd.DataFrame, val_weeks: int = 26, passes: int = 3):
        tr, va = df.iloc[:-val_weeks], df.iloc[-val_weeks:]
        mean_ad = {c: max(df[f"spend_{c}"].mean(), 1.0) for c in self.channels}
        params = {c: (0.3, 1.5 * mean_ad[c] / (1 - 0.3)) for c in self.channels}
        if self.priors and self.sigma is None:            # residual noise level from an uncalibrated fit
            pri, self.priors = self.priors, {}
            X0 = self._design(tr, params)
            self.sigma = float(np.std(tr.sales.to_numpy(float) - X0 @ self._solve(X0, tr.sales.to_numpy(float))))
            self.priors = pri

        def val_err(p):
            b = self._solve(self._design(tr, p), tr.sales.to_numpy(float), tr)
            pred = self._design(df, p) @ b
            return float(np.mean(np.abs(pred[-val_weeks:] - va.sales.to_numpy()) / va.sales.to_numpy()))

        best = val_err(params)
        for _ in range(passes):
            for c in self.channels:
                for th in THETAS:
                    for km in K_MULT:
                        cand = dict(params)
                        cand[c] = (th, km * mean_ad[c] / (1 - th))
                        e = val_err(cand)
                        if e < best - 1e-9:
                            best, params = e, cand
        self.params, self.val_mape = params, best
        self.coef = self._solve(self._design(df, params), df.sales.to_numpy(float), df)     # refit on all weeks
        self.df = df
        return self

    def contributions(self) -> dict[str, float]:
        nc = len(self.coef) - len(self.channels)
        X = self._design(self.df, self.params)
        return {c: float((X[:, nc + i] * self.coef[nc + i]).sum()) for i, c in enumerate(self.channels)}

    def roi(self) -> dict[str, float]:
        con = self.contributions()
        return {c: con[c] / self.df[f"spend_{c}"].sum() for c in self.channels}

    def steady_response(self, c, weekly_spend):
        nc = len(self.coef) - len(self.channels)
        th, K = self.params[c]
        return self.coef[nc + self.channels.index(c)] * hill(np.asarray(weekly_spend, float) / (1 - th), K)


def naive_ols_roi(df: pd.DataFrame, channels) -> dict[str, float]:
    X = np.column_stack([np.ones(len(df))] + [df[f"spend_{c}"].to_numpy(float) for c in channels])
    b, *_ = np.linalg.lstsq(X, df.sales.to_numpy(float), rcond=None)
    return {c: float(b[i + 1]) for i, c in enumerate(channels)}


def forecast_eval(df: pd.DataFrame, channels, horizon: int = 13) -> dict:
    """Fit on all but the last `horizon` weeks (spend plans for those weeks are known), forecast sales."""
    tr = df.iloc[:-horizon].reset_index(drop=True)
    m = MMM(channels).fit(tr)
    pred = m._design(df, m.params) @ m.coef
    actual = df.sales.to_numpy(float)[-horizon:]
    f = pred[-horizon:]
    snaive = df.sales.to_numpy(float)[-horizon - 52:-52] * (df.sales.iloc[-horizon - 13:-horizon].mean() / df.sales.iloc[-horizon - 65:-52].mean())
    mape = lambda p: float(np.mean(np.abs(p - actual) / actual))
    return {"horizon_weeks": horizon, "mape": {"mmm": round(mape(f), 4), "seasonal_naive": round(mape(snaive), 4)},
            "forecast": [round(float(x)) for x in f], "actual": [round(float(x)) for x in actual]}


def optimise_budget(response, channels, current: dict[str, float], step_frac: float = 0.01, min_frac: float = 0.5, max_frac: float = 1.5):
    """Greedy reallocation of the same total weekly budget, in small steps, to the channel with the
    highest marginal response. Guardrail: each channel stays within [min_frac, max_frac] x its current
    spend (default -50% to +50%), so a mis-estimated curve cannot move the whole budget."""
    total = sum(current.values())
    alloc = {c: current[c] * min_frac for c in channels}
    step = total * step_frac
    while sum(alloc.values()) + step <= total + 1e-6:
        gains = {}
        for c in channels:
            if alloc[c] + step > current[c] * max_frac:
                continue
            gains[c] = float(response(c, alloc[c] + step) - response(c, alloc[c]))
        if not gains:
            break
        best = max(gains, key=gains.get)
        alloc[best] += step
    return alloc


def true_response_fn(params):
    def f(c, weekly_spend):
        th, K, beta = params[c]
        return beta * hill(np.asarray(weekly_spend, float) / (1 - th), K)
    return f
