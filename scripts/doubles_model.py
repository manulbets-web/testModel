"""Walk-forward run of the doubles model on Kalshi's doubles events.

python scripts/doubles_model.py --name D1 --cfg '{"beta":0.35,"tau":0.6}'
Appends to logs/doubles_runs.jsonl and writes data/derived/dbl_preds_<name>.parquet.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D, metrics as M      # noqa: E402
from graphbt.doubles import DCfg, DoublesEngine   # noqa: E402

DER = ROOT / "data" / "derived"
BAR_CAP = 100.0


def load_events():
    ev = pd.read_parquet(DER / "dbl_events.parquet")
    op = pd.read_parquet(DER / "dbl_opps.parquet")
    op = op[op.before_close_min >= 150].copy()      # pre-match = at least 2.5 h before the market closed
    op["w"] = np.minimum(op.contracts, BAR_CAP)
    op["pa"] = np.where(op.backs_a, op.price, 1 - op.price)
    g = op.assign(wp=op.w * op.pa).groupby("event").agg(wp=("wp", "sum"), w=("w", "sum"), pvol=("contracts", "sum"))
    g["pa"] = g.wp / g.w
    ev = ev.merge(g[["pa", "pvol"]], left_on="event", right_index=True, how="left")
    return ev.sort_values(["closed", "event"]).reset_index(drop=True)


def run(name, cfgd, save=True, note=""):
    t0 = time.time()
    ev = load_events()
    th = pd.read_parquet(DER / "singles_theta.parquet")
    cfg = DCfg(**dict(cfgd, name=name))
    parts = []
    for tour in ("atp", "wta"):
        e = ev[ev.tour == tour]
        eng = DoublesEngine(e, th[th.tour == tour], cfg)
        parts.append(eng.run(int(e.day.min()), int(e.day.max())))
    pr = pd.concat(parts, ignore_index=True).merge(ev[["event", "tour", "level", "day", "closed", "settle_a", "pa", "pvol"]], on="event")
    pr["z"] = pr.d_hat / np.sqrt(1 + np.pi * pr["var"] / 8)
    pr["p"] = M.sigmoid(pr.d_hat)
    pr["p_u"] = M.sigmoid(pr.z)
    pr["month"] = pr.closed.dt.strftime("%Y-%m")
    cur = pr[(pr.state == "cur") & pr.settle_a.notna()]
    rec = {"name": name, "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "cfg": cfg.asdict(), "note": note, "secs": time.time() - t0}

    def block(x):
        r = {"n": int(len(x)), "ll_plain": float(M.logloss(x.settle_a, x.p).mean()), "ll_integrated": float(M.logloss(x.settle_a, x.p_u).mean())}
        k = x[x.pa.notna()]
        if len(k) > 50:
            dx, dy = (k.p_u - k.pa).values, (k.settle_a - k.pa).values
            b = float((dx * dy).sum() / (dx * dx).sum())
            r.update(n_priced=int(len(k)), ll_model_priced=float(M.logloss(k.settle_a, k.p_u).mean()), ll_kalshi=float(M.logloss(k.settle_a, k.pa.clip(.005, .995)).mean()),
                     share=b, share_se=float(np.sqrt(((dy - b * dx) ** 2 * dx ** 2).sum()) / (dx * dx).sum()))
        return r

    for lv in ("ITF", "Challenger", "Tour"):
        x = cur[cur.level == lv]
        rec[lv] = {"all": block(x), "tune_Jul_Sep": block(x[x.month <= "2026-09"]), "test_Oct_Dec": block(x[x.month >= "2026-10"])}
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "doubles_runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if save:
        pr.to_parquet(DER / f"dbl_preds_{name}.parquet", index=False)
    return rec, pr


def show(rec):
    for lv in ("ITF", "Challenger"):
        for per in ("tune_Jul_Sep", "test_Oct_Dec"):
            r = rec[lv][per]
            print(f"{rec['name']:<26} {lv:<10} {per:<13} n={r['n']:>5} ll plain {r['ll_plain']:.4f} integ {r['ll_integrated']:.4f} | priced n={r.get('n_priced', 0):>4} model {r.get('ll_model_priced', float('nan')):.4f} "
                  f"kalshi {r.get('ll_kalshi', float('nan')):.4f} share {r.get('share', float('nan')):+.3f} +- {r.get('share_se', float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="D1")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    rec, _ = run(a.name, json.loads(a.cfg), note=a.note)
    show(rec)
    print(f"{rec['secs']:.0f}s")
