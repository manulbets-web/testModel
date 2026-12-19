"""The model iterations, each run walk-forward over 2023-2026 with plain (point-estimate) probabilities.

M0 Elo -> M1 graph Bradley-Terry, flat prior -> M2 + hierarchy -> M3 + market edges (plain decay)
-> M4 + drift-aware market edges -> M5 + surface layer.  Writes reports/ladder.json.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from graphbt import data as D, elo, metrics as M   # noqa: E402
from run_model import run                           # noqa: E402

START, END = "2023-01-01", "2026-12-17"
PERIODS = {"tune_2023": ("2023-01-01", "2024-01-01"), "valid_2024": ("2024-01-01", "2025-01-01"), "test_2025_26": ("2025-01-01", "2027-01-01")}
BASE = dict(newton=1, half_life=480)
LADDER = [
    ("M1_graphBT_flat", dict(BASE, sigma_m=0.0, tau_s=0.0, tau_p=1.8, qual_groups=False, tau_g=1e-3), "results only; every player shrunk to one global mean (group means pinned to 0)"),
    ("M2_hierarchy", dict(BASE, sigma_m=0.0, tau_s=0.0, tau_p=1.2, tau_p_low=2.5), "results only; root -> entry group (tier x qualifying) -> player"),
    ("M3_market_expdecay", dict(BASE, sigma_m=0.7, tau_s=0.0, tau_p=1.2, tau_p_low=2.5), "+ closing lines as Gaussian edges, same exponential decay as results (best sigma_m of that family)"),
    ("M4_market_drift", dict(BASE, sigma_m=0.15, q_m=0.015, tau_s=0.0, tau_p=1.2, tau_p_low=2.5), "+ drift-aware market edges: var = sigma_m^2 + q_m * age"),
    ("M5_surface", dict(BASE, sigma_m=0.15, q_m=0.015, tau_s=0.25, tau_p=1.2, tau_p_low=2.5), "+ player x surface nodes"),
]


def by_period(pred):
    out = {}
    for k, (a, b) in PERIODS.items():
        d = pred[(pred.t >= a) & (pred.t < b)]
        out[k] = M.summarize(d, "p")
    return out


def main():
    res = {}
    # M0 Elo
    parts = []
    for tour in ("atp", "wta"):
        m = D.load(tour)
        m["d_hat"] = elo.run(m)
        parts.append(m[(m.t >= START)])
    e = pd.concat(parts)
    e["p"] = M.prob(e.d_hat.values)
    res["M0_elo"] = {"note": "Elo, K = 250 / (n + 5)^0.4, results only", "periods": by_period(e)}
    print("M0", {k: round(v["all"]["ll"], 5) for k, v in res["M0_elo"]["periods"].items()}, flush=True)
    for name, cfg, note in LADDER:
        rec, pred = run(name, cfg, START, END, save=(name == "M5_surface"), note="ladder: " + note)
        res[name] = {"note": note, "cfg": rec["cfg"], "secs": rec["secs"], "periods": by_period(pred)}
        print(name, {k: round(v["all"]["ll"], 5) for k, v in res[name]["periods"].items()}, flush=True)
        json.dump(res, open(ROOT / "reports" / "ladder.json", "w"), indent=1)


if __name__ == "__main__":
    main()
