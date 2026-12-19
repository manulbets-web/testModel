"""Walk-forward run of one configuration.  Appends a record to logs/runs.jsonl and saves the predictions.

python scripts/run_model.py --name M4 --cfg '{"sigma_m":0.3}' --start 2023-01-01 --end 2023-12-31 [--var] [--tours atp,wta]
"""
import argparse
import os
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D            # noqa: E402
from graphbt import metrics as M         # noqa: E402
from graphbt.engine import Config, Engine  # noqa: E402


def day_of(s):
    return int((np.datetime64(s) - D.EPOCH) / np.timedelta64(1, "D"))


def one(args):
    tour, cfgd, start, end, var, verbose, var_every = args
    cfg = Config(**cfgd)
    m = D.load(tour)
    t0 = time.time()
    eng = Engine(m, cfg)
    pred = eng.run(day_of(start), day_of(end), want_var=var, verbose=verbose, var_every=var_every)
    pred = pred.merge(m[["match_id", "t", "tour", "tier", "y", "p_open", "p_close", "surf", "qual"]], on="match_id")
    pred["secs"] = time.time() - t0
    return pred


def run(name, cfgd, start, end, var=False, tours=("atp", "wta"), save=True, verbose=False, note="", var_every=1):
    cfgd = dict(cfgd, name=name)
    with mp.Pool(len(tours)) as pool:
        parts = pool.map(one, [(t, cfgd, start, end, var, verbose, var_every) for t in tours])
    pred = pd.concat(parts, ignore_index=True)
    pred["p"] = M.prob(pred.d_hat.values)
    rec = {"name": name, "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "start": start, "end": end, "var": var, "var_every": var_every, "tours": list(tours),
           "cfg": Config(**cfgd).asdict(), "secs": float(pred.secs.max()), "note": note,
           "plain": M.summarize(pred, "p")}
    for t in tours:
        rec[f"plain_{t}"] = M.summarize(pred[pred.tour == t], "p")["all"]
    if var:
        pred["p_u"] = M.prob(pred.d_hat.values, pred["var"].values)
        v = pred[pred["var"].notna()]
        rec["integrated"] = M.summarize(v, "p_u")
        rec["plain_same_rows"] = M.summarize(v, "p")
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if save:
        out = ROOT / "data" / "derived" / "preds"
        out.mkdir(parents=True, exist_ok=True)
        pred.drop(columns=["secs"]).to_parquet(out / f"{name}_{start[:4]}_{end[:4]}.parquet", index=False)
    return rec, pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--var", action="store_true")
    ap.add_argument("--tours", default="atp,wta")
    ap.add_argument("--note", default="")
    ap.add_argument("--var-every", type=int, default=1)
    a = ap.parse_args()
    rec, _ = run(a.name, json.loads(a.cfg), a.start, a.end, a.var, tuple(a.tours.split(",")), verbose=True, note=a.note, var_every=a.var_every)
    print(json.dumps({k: rec[k] for k in ("name", "secs", "plain")}, indent=1))
