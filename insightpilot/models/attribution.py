"""Multi-touch attribution: rule-based (last, first, linear), Markov-chain removal effect and
Shapley values, scored against the true incremental share of each channel.

Every observational method inherits the same blind spot: users who already intend to buy
also search for the brand right before buying, so Search looks causal when it is mostly
capturing demand. That is why the toolbox also has a lift test (holdout experiment)."""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd


def _paths(journeys: pd.DataFrame):
    return [p.split(">") for p in journeys.path], journeys.converted.to_numpy()


def rule_based(journeys: pd.DataFrame, channels: list[str]) -> dict[str, dict[str, float]]:
    paths, conv = _paths(journeys)
    out = {k: dict.fromkeys(channels, 0.0) for k in ("last_touch", "first_touch", "linear")}
    for p, c in zip(paths, conv):
        if not c:
            continue
        out["last_touch"][p[-1]] += 1
        out["first_touch"][p[0]] += 1
        for ch in p:
            out["linear"][ch] += 1 / len(p)
    return {k: _norm(v) for k, v in out.items()}


def markov(journeys: pd.DataFrame, channels: list[str]) -> dict[str, float]:
    """First-order Markov chain over start -> channels -> conversion / null; credit = removal effect."""
    paths, conv = _paths(journeys)
    states = ["START"] + channels + ["CONV", "NULL"]
    ix = {s: i for i, s in enumerate(states)}
    C = np.zeros((len(states), len(states)))
    for p, c in zip(paths, conv):
        seq = ["START"] + p + (["CONV"] if c else ["NULL"])
        for a, b in zip(seq, seq[1:]):
            C[ix[a], ix[b]] += 1
    P = C / np.maximum(C.sum(1, keepdims=True), 1)

    def p_conv(removed=None):
        Q = P.copy()
        if removed is not None:
            j = ix[removed]
            Q[:, ix["NULL"]] += Q[:, j]      # traffic into the removed channel is lost
            Q[:, j] = 0
        transient = [ix["START"]] + [ix[c] for c in channels if c != removed]
        Qt = Q[np.ix_(transient, transient)]
        R = Q[np.ix_(transient, [ix["CONV"]])]
        N = np.linalg.solve(np.eye(len(transient)) - Qt, R)
        return float(N[0, 0])

    base = p_conv()
    return _norm({c: max(0.0, 1 - p_conv(c) / base) for c in channels})


def shapley(journeys: pd.DataFrame, channels: list[str]) -> dict[str, float]:
    """Shapley values with v(S) = conversion rate of users whose touched channel set is exactly S."""
    paths, conv = _paths(journeys)
    df = pd.DataFrame({"s": [frozenset(p) for p in paths], "c": conv})
    rate = df.groupby("s").c.mean().to_dict()
    n = len(channels)
    phi = dict.fromkeys(channels, 0.0)
    for ch in channels:
        others = [c for c in channels if c != ch]
        for k in range(n):
            w = factorial(k) * factorial(n - k - 1) / factorial(n)
            for S in combinations(others, k):
                S = frozenset(S)
                phi[ch] += w * (rate.get(S | {ch}, 0.0) - rate.get(S, 0.0))
    return _norm({c: max(0.0, v) for c, v in phi.items()})


def _norm(d):
    t = sum(d.values())
    return {k: (v / t if t else 0.0) for k, v in d.items()}


def compare_to_truth(methods: dict[str, dict[str, float]], truth: dict[str, float]) -> dict:
    out = {}
    for name, shares in methods.items():
        err = {c: shares[c] - truth[c] for c in truth}
        out[name] = {"total_abs_error": round(float(sum(abs(e) for e in err.values())), 4),
                     "most_over_credited": max(err, key=err.get), "most_under_credited": min(err, key=err.get),
                     "error_by_channel": {c: round(e, 4) for c, e in err.items()}}
    return out


def lift_shares(lifts: dict[str, dict]) -> dict[str, float]:
    return _norm({c: max(0.0, v["incremental_conversions"]) for c, v in lifts.items()})
