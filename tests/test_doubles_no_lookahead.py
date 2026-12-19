"""Doubles: the prices for state day T must not change when everything from day T on is hidden.

Run A: all events and all singles snapshots.  Run B: events after day T+1 removed, results and prices of events
closing on day T or later blanked, singles snapshots after day T removed.  Predictions made in state T (for events
closing on T and on T+1) must agree.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from doubles_model import load_events              # noqa: E402
from graphbt.doubles import DCfg, DoublesEngine    # noqa: E402

CFG = dict(beta=0.45, tau=0.6, tau_u=2.0)


def check(tour, T):
    ev = load_events()
    ev = ev[ev.tour == tour]
    th = pd.read_parquet(ROOT / "data" / "derived" / "singles_theta.parquet")
    th = th[th.tour == tour]
    a = DoublesEngine(ev, th, DCfg(**CFG)).run(T - 5, T)
    a = a[((a.state == "cur") & a.event.isin(ev.event[ev.day == T])) | ((a.state == "prev") & a.event.isin(ev.event[ev.day == T + 1]))]
    cut = ev[ev.day <= T + 1].copy()
    cut.loc[cut.day >= T, ["settle_a", "pa"]] = np.nan
    b = DoublesEngine(cut, th[th.day <= T], DCfg(**CFG)).run(T - 5, T)
    m = a.merge(b, on=["event", "state"], suffixes=("_a", "_b"))
    assert len(m) == len(a) and len(a) > 20
    return len(a), float(np.abs(m.d_hat_a - m.d_hat_b).max()), float(np.abs(m.var_a - m.var_b).max())


def test_doubles_no_lookahead():
    for tour, T in (("atp", 2130), ("wta", 2160)):     # 2026-11-01 and 2026-12-01
        n, dd, dv = check(tour, T)
        print(tour, T, "predictions", n, "max |d_hat diff|", dd, "max |var diff|", dv)
        assert dd < 1e-6 and dv < 1e-6


if __name__ == "__main__":
    test_doubles_no_lookahead()
