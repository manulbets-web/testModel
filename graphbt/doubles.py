"""Doubles: the same idea on a pair graph.

Every player has a doubles skill delta_i; a pair's strength is the sum of its two players; a match compares two pairs:

    d = delta_a1 + delta_a2 - delta_b1 - delta_b2          P(pair a wins) = sigmoid(d)

A match is therefore a hyperedge on four players (incidence row +1, +1, -1, -1).  Partners change from week to
week, so information about a player travels through every pairing he has been part of; a rating per pair cannot
use it.  The hierarchy ties the doubles skill to what is known from singles:

    delta_i ~ N(beta * theta_i(singles), tau^2)            players with a singles record
    delta_i ~ N(mu_g, tau_u^2),  mu_g ~ N(0, tau_g^2)      players without one, grouped by tour level

Optionally the exchange's own earlier pre-match prices enter as Gaussian edges on d, with variance
sigma_k^2 + q_k * age (as the Pinnacle closes do in the singles model).

The Hessian A = B' W B + prior is small and sparse (a few thousand players); it is factorised every day.
Var(d) = b' A^-1 b is the effective resistance of the hyperedge b = (+1, +1, -1, -1) and is used in the price.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

LEVELS = ["ITF", "Challenger", "Tour"]


@dataclasses.dataclass
class DCfg:
    beta: float = 0.35        # loading of singles skill in the prior mean of doubles skill
    tau: float = 0.6          # sd of doubles skill around beta * singles skill
    tau_u: float = 1.0        # sd for players with no singles record around their group mean
    tau_g: float = 2.0        # sd of the group means
    half_life: float = 240.0  # days; age weight of a doubles result
    sigma_k: float = 0.0      # noise of an earlier exchange price as a measurement of d; 0 -> not used
    q_k: float = 0.02         # drift variance per day of age for those price edges
    newton: int = 6
    name: str = "D"

    def asdict(self):
        return dataclasses.asdict(self)


class DoublesEngine:
    """One tour.  ev: time-sorted events with a1_key..b2_key, a1_id..b2_id, day, level, settle_a, pa (pre-match price or NaN)."""

    def __init__(self, ev: pd.DataFrame, theta: pd.DataFrame, cfg: DCfg):
        self.cfg = cfg
        self.ev = ev.reset_index(drop=True)
        keys = pd.unique(self.ev[["a1_key", "a2_key", "b1_key", "b2_key"]].values.ravel())
        self.kidx = {k: i for i, k in enumerate(keys)}
        self.P = len(keys)
        self.N = self.P + len(LEVELS)
        self.idx = np.column_stack([self.ev[c + "_key"].map(self.kidx).values for c in ("a1", "a2", "b1", "b2")])
        self.day = self.ev.day.values.astype(int)
        self.y = self.ev.settle_a.values.astype(float)
        pa = self.ev.pa.values.astype(float)
        self.mk = np.log(np.clip(pa, 0.02, 0.98) / (1 - np.clip(pa, 0.02, 0.98)))
        self.has_m = np.isfinite(pa) & (cfg.sigma_k > 0)
        self.has_y = np.isfinite(self.y)
        # singles id per player node (NaN if none) and the level a no-singles player is first seen at
        sid = np.full(self.P, np.nan)
        lvl = np.zeros(self.P, int)
        lv = self.ev.level.map({l: i for i, l in enumerate(LEVELS)}).values
        first = np.full(self.P, len(self.ev))
        for j in range(4):                                   # earliest event of each player, whichever slot he is in
            np.minimum.at(first, self.idx[:, j], np.arange(len(self.ev)))
        lvl[:] = lv[first]
        for j, c in enumerate(("a1", "a2", "b1", "b2")):
            ids = self.ev[c + "_id"].values
            hit = first[self.idx[:, j]] == np.arange(len(self.ev))
            sid[self.idx[hit, j]] = ids[hit]
        self.sid, self.lvl = sid, lvl
        self.theta = theta.set_index(["id", "day"]).theta if len(theta) else pd.Series(dtype=float)
        self.th_by_day = {d: g.set_index("id").theta for d, g in theta.groupby("day")}
        self.delta = np.zeros(self.N)
        self.cold = True

    def prior(self, T):
        """Prior mean and precision of every node for state T (singles snapshot of day T)."""
        cfg = self.cfg
        th = self.th_by_day.get(T)
        s = np.full(self.P, np.nan)
        if th is not None:
            ok = np.isfinite(self.sid)
            s[ok] = th.reindex(self.sid[ok].astype(int)).values
        known = np.isfinite(s)
        return s, known

    def fit(self, T):
        """MAP given every doubles match that closed before day T.  Returns (delta, solver, known mask, singles skills, hi)."""
        cfg = self.cfg
        hi = np.searchsorted(self.day, T, side="left")
        ix = self.idx[:hi]
        age = T - self.day[:hi]
        w = np.exp2(-age / cfg.half_life)
        s, known = self.prior(T)
        P, N = self.P, self.N
        # prior: known players pulled to beta*s; unknown players tied to their level node; level nodes to 0
        prec = np.zeros(N)
        mean = np.zeros(N)
        prec[:P][known] = 1 / cfg.tau ** 2
        mean[:P][known] = cfg.beta * s[known]
        u = np.flatnonzero(~known)
        g = P + self.lvl[u]
        ku = np.full(len(u), 1 / cfg.tau_u ** 2)
        tn = np.arange(P, N)
        A0 = sp.csr_matrix((np.concatenate([prec, ku, ku, -ku, -ku, np.full(N - P, 1 / cfg.tau_g ** 2)]),
                            (np.concatenate([np.arange(N), u, g, u, g, tn]), np.concatenate([np.arange(N), u, g, g, u, tn]))), shape=(N, N))
        d = self.delta.copy()
        fresh = known & (d[:P] == 0)
        d[:P][fresh] = mean[:P][fresh]
        hy, hm = self.has_y[:hi], self.has_m[:hi]
        mp = np.where(hm, 1.0 / (cfg.sigma_k ** 2 + cfg.q_k * age), 0.0) if cfg.sigma_k > 0 else np.zeros(hi)
        sign = np.array([1.0, 1.0, -1.0, -1.0])
        rr = np.concatenate([ix[:, a] for a in range(4) for b in range(4)]) if hi else np.zeros(0, int)
        cc = np.concatenate([ix[:, b] for a in range(4) for b in range(4)]) if hi else np.zeros(0, int)
        sg = np.concatenate([np.full(hi, sign[a] * sign[b]) for a in range(4) for b in range(4)]) if hi else np.zeros(0)
        lu = None
        for it in range(cfg.newton if self.cold else 2):
            dd = d[ix[:, 0]] + d[ix[:, 1]] - d[ix[:, 2]] - d[ix[:, 3]]
            p = 1 / (1 + np.exp(-dd))
            r = np.where(hy, w * (np.nan_to_num(self.y[:hi]) - p), 0.0) + mp * np.where(hm, np.nan_to_num(self.mk[:hi]) - dd, 0.0)
            h = np.where(hy, w * p * (1 - p), 0.0) + mp
            grad = -(A0 @ d) + prec * mean
            for a in range(4):
                grad += np.bincount(ix[:, a], sign[a] * r, N)
            A = (A0 + sp.csr_matrix((sg * np.tile(h, 16), (rr, cc)), shape=(N, N))).tocsc()
            lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            d = d + lu.solve(grad)
        self.cold = False
        self.delta = d
        return d, lu, known, s, hi

    def predict(self, rows, d, lu):
        ix = self.idx[rows]
        dd = d[ix[:, 0]] + d[ix[:, 1]] - d[ix[:, 2]] - d[ix[:, 3]]
        B = np.zeros((self.N, len(rows)))
        j = np.arange(len(rows))
        for a, sg in enumerate((1.0, 1.0, -1.0, -1.0)):
            np.add.at(B, (ix[:, a], j), sg)
        X = lu.solve(B)
        var = np.einsum("ij,ij->j", B, X)
        return dd, var

    def run(self, t0: int, t1: int):
        """For every state day T in [t0, t1]: predict the events closing on T ('cur') and on T+1 ('prev')."""
        out = []
        cnt = np.zeros(self.P)
        for T in range(t0, t1 + 1):
            rows_cur = np.flatnonzero(self.day == T)
            rows_prev = np.flatnonzero(self.day == T + 1)
            if not len(rows_cur) and not len(rows_prev):
                continue
            d, cf, known, s, hi = self.fit(T)
            n_prior = np.bincount(self.idx[:hi].ravel(), minlength=self.P)
            for state, rows in (("cur", rows_cur), ("prev", rows_prev)):
                if not len(rows):
                    continue
                dd, var = self.predict(rows, d, cf)
                ix = self.idx[rows]
                sx = s[ix[:, 0]] + s[ix[:, 1]] - s[ix[:, 2]] - s[ix[:, 3]]
                out.append(pd.DataFrame({"event": self.ev.event.values[rows], "state": state, "d_hat": dd, "var": var, "singles_x": sx,
                                         "n_known": known[ix].sum(1), "min_prior_matches": n_prior[ix].min(1), "sum_prior_matches": n_prior[ix].sum(1)}))
        return pd.concat(out, ignore_index=True)
