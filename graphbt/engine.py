"""Hierarchical Bradley-Terry on a graph.

Every unknown is a node; every piece of information is a weighted edge:

    root (grounded) -- tier -- player -- player x surface == matches ==> opponent x surface

* prior edges (root-tier, tier-player, player-surface) carry the hierarchy: precision 1/tau^2
* a result is an edge with a Bernoulli-logit likelihood
* a sharp closing (or opening) line is an edge with a Gaussian likelihood on the logit:
  the market "measured" theta_a - theta_b with noise sigma_m  (HodgeRank on the odds graph)
* every data edge is down-weighted by age: 2^(-age / half_life)

The MAP is found by Newton steps; each step is one solve with a grounded weighted graph
Laplacian A.  The Laplace-approximation variance of a skill difference,
(e_a - e_b)' A^-1 (e_a - e_b), is the effective resistance between the two nodes of that
weighted graph.  That number is the model's built-in uncertainty.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import pypardiso
    _PARDISO = True
except Exception:      # pragma: no cover
    _PARDISO = False

from .data import BO5_SCALE

N_TIER = 5
N_GROUP = 2 * N_TIER      # entry group = tier of first match x (first match was in qualifying)


@dataclasses.dataclass
class Config:
    half_life: float = 240.0      # days; age at which a data edge counts half
    window: int = 1095            # days of history kept as edges
    tau_p: float = 1.0            # sd of a player around the entry-group mean (logit units)
    tau_p_low: float = 0.0        # if > 0: sd for players who entered at ITF/junior level (tiers 0, 1, 4); tau_p then applies to tiers 2, 3
    qual_groups: bool = True      # split each entry tier by whether the first match was a qualifying match
    tau_g: float = 3.0            # sd of a tier mean around the root
    tau_s: float = 0.35           # sd of a player's surface offset; 0 -> no surface nodes
    sigma_m: float = 0.35         # sd of the closing line as a measurement of the skill difference; 0 -> no market edges
    sigma_o: float = 0.0          # same for an opening line when no close exists; 0 -> not used
    use_results: bool = True
    newton: int = 2               # Newton steps per day
    clip_m: float = 4.5           # market logits are clipped to +-clip_m
    cg_tol: float = 1e-6
    half_life_m: float = 0.0      # separate half-life for market edges; 0 -> same as half_life
    q_m: float = 0.0              # drift variance added to a market edge's noise: var = sigma^2 + q_m * age^alpha_m
    alpha_m: float = 1.0
    name: str = "cfg"

    def asdict(self):
        return dataclasses.asdict(self)


def _logit(p):
    return np.log(p / (1 - p))


class Engine:
    def __init__(self, matches: pd.DataFrame, cfg: Config):
        self.cfg = cfg
        m = matches.reset_index(drop=True)
        self.m = m
        ids, inv = np.unique(np.concatenate([m.a_id.values, m.b_id.values]), return_inverse=True)
        self.ids = ids
        P = self.P = len(ids)
        self.ia, self.ib = inv[: len(m)], inv[len(m):]
        # tier of a player = tier of the first match he or she appears in (known when first needed)
        first = np.full(P, -1)
        for arr in (self.ia, self.ib):
            # matches are time sorted; keep the earliest
            idx = np.arange(len(m))
            order = np.argsort(arr, kind="stable")
            a_sorted = arr[order]
            starts = np.r_[0, np.flatnonzero(np.diff(a_sorted)) + 1]
            f = idx[order][starts]
            pl = a_sorted[starts]
            better = (first[pl] < 0) | (f < first[pl])
            first[pl[better]] = f[better]
        self.ptier = m.tier.values[first]
        self.pgroup = 2 * self.ptier + (m.qual.values[first].astype(int) if cfg.qual_groups else 0)
        self.surface = cfg.tau_s > 0
        self.n_player_nodes = P * 4 if self.surface else P
        self.N = self.n_player_nodes + N_GROUP
        surf = m.surf.values
        self.ua = (P + 3 * self.ia + surf) if self.surface else self.ia
        self.ub = (P + 3 * self.ib + surf) if self.surface else self.ib
        self.scale = np.where(m.bo5.values, BO5_SCALE, 1.0)
        self.day = m.day.values.astype(int)
        self.y = m.y.values.astype(float)
        # market measurement per match (bo3 logit scale): close, else open if allowed
        mk = np.full(len(m), np.nan)
        prec = np.zeros(len(m))
        if cfg.sigma_m > 0:
            pc = m.p_close.values
            ok = np.isfinite(pc)
            mk[ok] = np.clip(_logit(np.clip(pc[ok], 1e-4, 1 - 1e-4)), -cfg.clip_m, cfg.clip_m) / self.scale[ok]
            prec[ok] = 1.0 / cfg.sigma_m ** 2
            if cfg.sigma_o > 0:
                po = m.p_open.values
                ok2 = np.isfinite(po) & ~ok
                mk[ok2] = np.clip(_logit(np.clip(po[ok2], 1e-4, 1 - 1e-4)), -cfg.clip_m, cfg.clip_m) / self.scale[ok2]
                prec[ok2] = 1.0 / cfg.sigma_o ** 2
        self.mk, self.mprec = mk, prec
        self.has_y = np.isfinite(self.y) & cfg.use_results
        self.has_m = prec > 0
        # static prior Laplacian
        rows, cols, vals = [], [], []

        def edge(u, v, k):
            rows.extend([u, v, u, v]); cols.extend([u, v, v, u]); vals.extend([k, k, -k, -k])

        u = np.arange(P)
        t = self.n_player_nodes + self.pgroup
        tp = np.where(np.isin(self.ptier, (0, 1, 4)) & (cfg.tau_p_low > 0), cfg.tau_p_low if cfg.tau_p_low > 0 else cfg.tau_p, cfg.tau_p)
        kp = 1.0 / tp ** 2
        R = [u, t, u, t]; C = [u, t, t, u]; V = [kp, kp, -kp, -kp]
        if self.surface:
            ks = 1.0 / cfg.tau_s ** 2
            for s in range(3):
                sn = P + 3 * u + s
                k = np.full(P, ks)
                R += [sn, u, sn, u]; C += [sn, u, u, sn]; V += [k, k, -k, -k]
        tn = self.n_player_nodes + np.arange(N_GROUP)
        R.append(tn); C.append(tn); V.append(np.full(N_GROUP, 1.0 / cfg.tau_g ** 2))
        self.A_prior = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(self.N, self.N))
        self.theta = np.zeros(self.N)
        self.lu = None
        self.fit_day = None

    # ---- one Newton solve on edges [lo, hi) with weights as of day D
    def _system(self, lo, hi, D):
        cfg = self.cfg
        sl = slice(lo, hi)
        w = np.exp2(-(D - self.day[sl]) / cfg.half_life)
        ua, ub = self.ua[sl], self.ub[sl]
        d = self.theta[ua] - self.theta[ub]
        s = self.scale[sl]
        hy = self.has_y[sl]
        hm = self.has_m[sl]
        p = 1.0 / (1.0 + np.exp(-s * d))
        r = np.zeros(hi - lo)
        h = np.zeros(hi - lo)
        r[hy] += (w * s * (np.nan_to_num(self.y[sl]) - p))[hy]
        h[hy] += (w * s * s * p * (1 - p))[hy]
        wm = w if cfg.half_life_m <= 0 else np.exp2(-(D - self.day[sl]) / cfg.half_life_m)
        if cfg.q_m > 0:      # an old line measured the skill gap of that day; the gap has drifted since
            mp = wm / (1.0 / np.maximum(self.mprec[sl], 1e-12) + cfg.q_m * (D - self.day[sl]) ** cfg.alpha_m)
        else:
            mp = wm * self.mprec[sl]
        r[hm] += (mp * (np.nan_to_num(self.mk[sl]) - d))[hm]
        h[hm] += mp[hm]
        g = np.bincount(ua, r, self.N) - np.bincount(ub, r, self.N) - self.A_prior @ self.theta
        A = sp.csr_matrix((np.concatenate([h, h, -h, -h]),
                           (np.concatenate([ua, ub, ua, ub]), np.concatenate([ua, ub, ub, ua]))), shape=(self.N, self.N)) + self.A_prior
        return A, g

    def fit(self, hi, D, iters=None):
        """Newton steps using matches [lo, hi) (all before day D+1); keeps theta warm."""
        lo = np.searchsorted(self.day, D - self.cfg.window, side="left")
        A = None
        for _ in range(iters or self.cfg.newton):
            A, g = self._system(lo, hi, D)
            dg = A.diagonal()
            step, info = spla.cg(A, g, rtol=self.cfg.cg_tol, maxiter=600, M=sp.diags(1.0 / dg))
            self.theta += step
        self.hi = hi
        self.fit_day = D
        self.lo = lo

    def factorize(self):
        """Factorise the Hessian (grounded Laplacian) at the current fit."""
        A, _ = self._system(self.lo, self.hi, self.fit_day)
        if _PARDISO:
            self._At = sp.triu(A, format="csr")
            if getattr(self, "_solver", None) is not None:
                self._solver.free_memory(everything=True)      # PARDISO keeps its factors until told otherwise
            self._solver = pypardiso.PyPardisoSolver(mtype=2)
            self._solver.factorize(self._At)
            self._solve = lambda rhs: self._solver.solve(self._At, rhs)
        else:
            lu = spla.splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            self._solve = lu.solve

    def var_diff(self, na, nb):
        """Effective resistance between node pairs (Laplace variance of theta_a - theta_b)."""
        k = len(na)
        out = np.zeros(k)
        for c0 in range(0, k, 256):
            c1 = min(k, c0 + 256)
            rhs = np.zeros((self.N, c1 - c0))
            j = np.arange(c1 - c0)
            rhs[na[c0:c1], j] += 1.0
            rhs[nb[c0:c1], j] -= 1.0
            x = self._solve(rhs)
            out[c0:c1] = x[na[c0:c1], j] - x[nb[c0:c1], j]
        return out

    def run(self, pred_start: int, pred_end: int | None = None, want_var: bool = False, verbose: bool = False, var_every: int = 1):
        """Walk forward one day at a time.  Day D's matches are predicted from everything dated before D."""
        day = self.day
        pred_end = int(day.max()) if pred_end is None else pred_end
        days = np.unique(day[(day >= pred_start) & (day <= pred_end)])
        hi0 = np.searchsorted(day, pred_start, side="left")
        t0 = time.time()
        self.fit(hi0, pred_start - 1, iters=8)          # burn-in fit
        n = len(self.m)
        d_hat = np.full(n, np.nan)
        var = np.full(n, np.nan)
        wa = np.full(n, np.nan)
        wb = np.full(n, np.nan)
        for i, D in enumerate(days):
            lo_d = np.searchsorted(day, D, side="left")
            hi_d = np.searchsorted(day, D, side="right")
            sl = slice(lo_d, hi_d)
            d_hat[sl] = self.scale[sl] * (self.theta[self.ua[sl]] - self.theta[self.ub[sl]])
            # weighted number of earlier data edges per player (diagnostic only)
            lo = self.lo
            wgt = np.exp2(-(D - day[lo:lo_d]) / self.cfg.half_life) * (self.has_y[lo:lo_d] | self.has_m[lo:lo_d])
            cnt = np.bincount(self.ia[lo:lo_d], wgt, self.P) + np.bincount(self.ib[lo:lo_d], wgt, self.P)
            wa[sl], wb[sl] = cnt[self.ia[sl]], cnt[self.ib[sl]]
            if want_var and D % var_every == 0:
                self.factorize()
                var[sl] = self.scale[sl] ** 2 * self.var_diff(self.ua[sl], self.ub[sl])
            self.fit(hi_d, D)
            if verbose and i % 100 == 0:
                print(f"  day {D} ({i}/{len(days)}) {time.time() - t0:.0f}s", flush=True)
        out = self.m[["match_id"]].copy()
        out["d_hat"], out["var"], out["wa"], out["wb"] = d_hat, var, wa, wb
        return out[(day >= pred_start) & (day <= pred_end)]
