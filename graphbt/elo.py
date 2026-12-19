"""Baseline M0: plain Elo with a games-played K factor (538-style).  Results only, no graph."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BO5_SCALE


def run(m: pd.DataFrame, k0: float = 250.0, off: float = 5.0, shape: float = 0.4) -> np.ndarray:
    """Returns the pre-match logit that a beats b for every row (rows are time sorted)."""
    ids, inv = np.unique(np.concatenate([m.a_id.values, m.b_id.values]), return_inverse=True)
    ia, ib = inv[: len(m)], inv[len(m):]
    r = np.full(len(ids), 1500.0)
    n = np.zeros(len(ids))
    out = np.zeros(len(m))
    y = m.y.values
    sc = np.where(m.bo5.values, BO5_SCALE, 1.0)
    c = np.log(10) / 400.0
    for i in range(len(m)):
        a, b = ia[i], ib[i]
        d = c * (r[a] - r[b])
        out[i] = sc[i] * d
        if y[i] == y[i]:
            p = 1.0 / (1.0 + np.exp(-d))
            ka = k0 / (n[a] + off) ** shape
            kb = k0 / (n[b] + off) ** shape
            r[a] += ka * (y[i] - p)
            r[b] -= kb * (y[i] - p)
            n[a] += 1
            n[b] += 1
    return out
