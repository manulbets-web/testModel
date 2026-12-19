"""Fit the production configuration on everything up to the last day and save the parameter estimates:
entry-group means and the highest-rated players (a face-validity check).  Writes reports/final_state.json."""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D                 # noqa: E402
from graphbt.engine import Config, Engine     # noqa: E402

CFG = dict(tau_s=0.0, newton=1, tau_p=1.2, tau_p_low=2.5, half_life=480, sigma_m=0.15, q_m=0.015)


def main():
    out = {"cfg": CFG}
    for tour in ("atp", "wta"):
        m = D.load(tour)
        e = Engine(m, Config(**CFG))
        last = int(m.day.max())
        e.fit(len(m), last, iters=10)
        names = {}
        for i, n in zip(m.a_id.values, m.a_name.values):
            names[i] = n
        for i, n in zip(m.b_id.values, m.b_name.values):
            names[i] = n
        g = e.theta[e.n_player_nodes:]
        cnt = np.bincount(e.pgroup, minlength=len(g))
        groups = [{"group": f"{D.TIER_NAMES[k // 2]}, first match {'in qualifying' if k % 2 else 'in main draw'}", "mean_skill": float(g[k]), "players": int(cnt[k])} for k in range(len(g)) if cnt[k]]
        recent = np.zeros(e.P, bool)
        sel = m.day.values >= last - 120
        recent[e.ia[sel]] = True
        recent[e.ib[sel]] = True
        th = np.where(recent, e.theta[: e.P], -99)
        top = np.argsort(-th)[:10]
        out[tour] = {"as_of": str(m.t.max())[:10], "players": int(e.P), "entry_groups": groups,
                     "top10_active": [{"player": names[e.ids[i]], "skill": float(th[i])} for i in top]}
        print(tour, json.dumps(out[tour], indent=0)[:1500])
    json.dump(out, open(ROOT / "reports" / "final_state.json", "w"), indent=1)


if __name__ == "__main__":
    main()
