"""Daily snapshots of singles skill for the players who appear in Kalshi doubles markets.

For each day D from 2026-06-20, the production singles model is fitted on everything dated before D and the skill
of every doubles player with a singles record is saved, with the weighted number of singles matches behind it.
Writes data/derived/singles_theta.parquet (id, tour, day, theta, w).
"""
import os
os.environ.setdefault("MKL_NUM_THREADS", "1")
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D                 # noqa: E402
from graphbt.engine import Config, Engine     # noqa: E402

CFG = dict(tau_s=0.0, newton=1, tau_p=1.2, tau_p_low=2.5, half_life=480, sigma_m=0.15, q_m=0.015)
START = "2026-06-20"


def main():
    ev = pd.read_parquet(ROOT / "data" / "derived" / "dbl_events.parquet")
    out = []
    for tour in ("atp", "wta"):
        want = pd.unique(ev.loc[ev.tour == tour, [c + "_id" for c in ("a1", "a2", "b1", "b2")]].values.ravel())
        want = want[~np.isnan(want)].astype(int)
        m = D.load(tour)
        e = Engine(m, Config(**CFG))
        idx = np.searchsorted(e.ids, want)
        ok = (idx < e.P) & (e.ids[np.minimum(idx, e.P - 1)] == want)
        want, idx = want[ok], idx[ok]
        d0 = int((np.datetime64(START) - D.EPOCH) / np.timedelta64(1, "D"))
        last = int(ev.day.max()) + 1
        hi = np.searchsorted(e.day, d0, side="left")
        e.fit(hi, d0 - 1, iters=8)
        first_day = np.full(e.P, 10 ** 9)
        np.minimum.at(first_day, e.ia, e.day)
        np.minimum.at(first_day, e.ib, e.day)
        for dday in range(d0, last + 1):
            lo = e.lo
            wgt = np.exp2(-(dday - e.day[lo:hi]) / e.cfg.half_life) * (e.has_y[lo:hi] | e.has_m[lo:hi])
            cnt = np.bincount(e.ia[lo:hi], wgt, e.P) + np.bincount(e.ib[lo:hi], wgt, e.P)
            seen = first_day[idx] < dday                 # a player is only "known" once he has a singles match before D
            out.append(pd.DataFrame({"id": want[seen], "tour": tour, "day": dday, "theta": e.theta[idx[seen]], "w": cnt[idx[seen]]}))
            hi2 = np.searchsorted(e.day, dday, side="right")
            if hi2 > hi:
                hi = hi2
                e.fit(hi, dday)
        print(tour, "players", len(want), "days", last - d0 + 1, flush=True)
    o = pd.concat(out, ignore_index=True)
    o.to_parquet(ROOT / "data" / "derived" / "singles_theta.parquet", index=False)
    print(len(o), o.theta.describe().round(2).to_dict())


if __name__ == "__main__":
    main()
