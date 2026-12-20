"""Scoring helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TIER_NAMES


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return np.log(p / (1 - p))


def prob(d_hat, var=None):
    """Predictive probability; with a variance, the logistic-normal integral (MacKay's approximation)."""
    if var is None:
        return sigmoid(d_hat)
    return sigmoid(d_hat / np.sqrt(1.0 + np.pi * np.nan_to_num(var) / 8.0))


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def slope(y, z):
    """Logistic regression y ~ b*z (no intercept): calibration slope of a logit forecast."""
    b = 0.0                       # Newton from zero: the log likelihood is concave, and a start at 1 can overshoot when z is wide
    for _ in range(50):
        p = sigmoid(np.clip(b * z, -30, 30))
        g = np.sum((y - p) * z)
        h = np.sum(p * (1 - p) * z * z)
        step = g / max(h, 1e-9)
        b += float(np.clip(step, -0.5, 0.5))
        if abs(step) < 1e-10:
            break
    return b


def summarize(df: pd.DataFrame, pcol: str = "p") -> dict:
    """df: rows with y, p (model), p_open, p_close, tier.  Returns metrics overall and by tier."""
    out = {}

    def block(d):
        r = {"n": int(len(d)), "ll": float(logloss(d.y, d[pcol]).mean()), "acc": float(((d[pcol] > 0.5) == (d.y > 0.5)).mean())}
        c = d[d.p_close.notna()]
        if len(c):
            r.update(n_close=int(len(c)), ll_model_c=float(logloss(c.y, c[pcol]).mean()), ll_close=float(logloss(c.y, c.p_close).mean()))
        o = d[d.p_open.notna()]
        if len(o):
            r.update(n_open=int(len(o)), ll_model_o=float(logloss(o.y, o[pcol]).mean()), ll_open=float(logloss(o.y, o.p_open).mean()))
        return r

    d = df[df.y.notna() & df[pcol].notna()]
    out["all"] = block(d)
    for t, name in enumerate(TIER_NAMES[:4]):
        if (d.tier == t).any():
            out[name] = block(d[d.tier == t])
    return out
