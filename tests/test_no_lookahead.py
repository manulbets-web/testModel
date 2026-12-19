"""Day D's predictions must not change when everything dated D or later is hidden from the model.

Run A: the full match table.  Run B: matches after D removed, and D's own results and odds blanked.
The two sets of day-D predictions (and variances) have to agree to solver tolerance.
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D                 # noqa: E402
from graphbt.engine import Config, Engine     # noqa: E402

CFG = dict(tau_s=0.0, newton=1, tau_p=1.2, tau_p_low=2.5, half_life=480, sigma_m=0.15, q_m=0.015)


def check(tour="wta", date="2026-09-15"):
    d = int((np.datetime64(date) - D.EPOCH) / np.timedelta64(1, "D"))
    full = D.load(tour)
    a = Engine(full, Config(**CFG)).run(d - 3, d, want_var=True)
    cut = full[full.day <= d].copy()
    hide = cut.day >= d
    for c in ("y", "p_open", "p_close"):
        cut.loc[hide, c] = np.nan
    b = Engine(cut, Config(**CFG)).run(d - 3, d, want_var=True)
    ids = full.match_id[full.day == d].values
    a = a.set_index("match_id").loc[ids]
    b = b.set_index("match_id").loc[ids]
    return len(ids), float(np.abs(a.d_hat - b.d_hat).max()), float(np.abs(a["var"] - b["var"]).max())


def test_no_lookahead():
    for tour, date in (("wta", "2026-09-15"), ("atp", "2026-06-10")):
        n, dd, dv = check(tour, date)
        print(tour, date, "matches", n, "max |d_hat diff|", dd, "max |var diff|", dv)
        assert n > 20 and dd < 1e-4 and dv < 1e-4


if __name__ == "__main__":
    test_no_lookahead()
