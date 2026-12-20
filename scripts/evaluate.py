"""Score the production run against results and against Pinnacle's opening and closing lines.

Reads data/derived/preds/M4var_{atp,wta}_2023_2026.parquet, writes reports/eval.json and
data/derived/model_probs.parquet (what the Kalshi backtest reads).
"""
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D, metrics as M   # noqa: E402

PERIODS = {"tune_2023": ("2023-01-01", "2024-01-01"), "valid_2024": ("2024-01-01", "2025-01-01"), "test_2025_26": ("2025-01-01", "2027-01-01")}
LEVELS = {"ITF": (0, 1), "Challenger": (2,), "Tour": (3,)}
RNG = np.random.default_rng(7)


def logistic_fit(X, y, iters=40):
    """Plain logistic regression without intercept.  Returns (beta, se)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = M.sigmoid(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        b = b + np.linalg.solve(H, X.T @ (y - p))
    p = M.sigmoid(X @ b)
    H = (X * (p * (1 - p))[:, None]).T @ X
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def boot_ci(day, num, den, reps=1000):
    """Day-clustered bootstrap of sum(num)/sum(den)."""
    g = pd.DataFrame({"d": day, "n": num, "s": den}).groupby("d").sum()
    n, s = g.n.values, g.s.values
    idx = RNG.integers(0, len(g), size=(reps, len(g)))
    r = n[idx].sum(1) / s[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def main():
    pr = pd.concat([pd.read_parquet(ROOT / "data" / "derived" / "preds" / f"M4var_{t}_2023_2026.parquet") for t in os.environ.get("TOURS", "atp,wta").split(",")], ignore_index=True)
    mt = D.load()[["match_id", "day", "oa_open", "ob_open", "oa_close", "ob_close", "round", "cat", "tourney", "a_id", "b_id", "wo", "ret"]]
    d = pr.merge(mt, on="match_id")
    d["z"] = d.d_hat / np.sqrt(1 + np.pi * d["var"] / 8)          # uncertainty-discounted logit
    d["p"] = M.sigmoid(d.d_hat)
    d["p_u"] = M.sigmoid(d.z)
    d["level"] = np.select([d.tier <= 1, d.tier == 2, d.tier == 3], ["ITF", "Challenger", "Tour"], "Other")
    d["period"] = np.select([d.t < "2024-01-01", d.t < "2025-01-01"], ["tune_2023", "valid_2024"], "test_2025_26")
    out = {"n_predictions": int(len(d)), "variance_quantiles": {str(q): float(d["var"].quantile(q)) for q in (.05, .25, .5, .75, .95, .99)}}

    # 1. log loss: plain vs integrated vs market, by period and level
    sc = {}
    for per in PERIODS:
        for lv in ["all"] + list(LEVELS):
            x = d[(d.period == per) & d.y.notna()]
            if lv != "all":
                x = x[x.level == lv]
            r = {"n": int(len(x)), "ll_plain": float(M.logloss(x.y, x.p).mean()), "ll_integrated": float(M.logloss(x.y, x.p_u).mean())}
            o = x[x.p_open.notna()]
            r.update(n_open=int(len(o)), ll_integrated_openset=float(M.logloss(o.y, o.p_u).mean()), ll_plain_openset=float(M.logloss(o.y, o.p).mean()),
                     ll_open=float(M.logloss(o.y, o.p_open).mean()))
            c = x[x.p_close.notna()]
            r.update(n_close=int(len(c)), ll_integrated_closeset=float(M.logloss(c.y, c.p_u).mean()), ll_close=float(M.logloss(c.y, c.p_close).mean()))
            n0 = x[x.p_open.isna()]
            r.update(n_noline=int(len(n0)), ll_integrated_noline=float(M.logloss(n0.y, n0.p_u).mean()), ll_plain_noline=float(M.logloss(n0.y, n0.p).mean()))
            sc[f"{per}|{lv}"] = r
    out["scores"] = sc

    # 2. calibration of the integrated probability (test period), favourite side
    x = d[(d.period == "test_2025_26") & d.y.notna()].copy()
    pf = np.where(x.p_u >= .5, x.p_u, 1 - x.p_u)
    yf = np.where(x.p_u >= .5, x.y, 1 - x.y)
    bins = [.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, 1.0001]
    cal = []
    for lv in ["all", "ITF", "Challenger", "Tour"]:
        sel = np.ones(len(x), bool) if lv == "all" else (x.level.values == lv)
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = sel & (pf >= lo) & (pf < hi)
            if s.sum() > 50:
                cal.append({"level": lv, "bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(s.sum()), "pred": float(pf[s].mean()), "actual": float(yf[s].mean())})
    out["calibration_test"] = cal
    out["slope_test"] = {lv: {"plain": float(M.slope(x.y.values[x.level.values == lv], x.d_hat.values[x.level.values == lv])),
                              "integrated": float(M.slope(x.y.values[x.level.values == lv], x.z.values[x.level.values == lv]))} for lv in LEVELS}

    # 3. does uncertainty mean anything?  model error and model-vs-open gap by variance quintile (test period, open set)
    o = d[(d.period == "test_2025_26") & d.y.notna() & d.p_open.notna()].copy()
    o["vq"] = pd.qcut(o["var"], 5, labels=False)
    out["by_variance_quintile_test_openset"] = [
        {"quintile": int(q), "n": int(len(g)), "var_median": float(g["var"].median()), "ll_plain": float(M.logloss(g.y, g.p).mean()),
         "ll_integrated": float(M.logloss(g.y, g.p_u).mean()), "ll_open": float(M.logloss(g.y, g.p_open).mean()),
         "mean_abs_gap_logit": float(np.abs(g.z - M.logit(g.p_open)).mean())} for q, g in o.groupby("vq")]

    # 4. blend with the opening line: y ~ a*logit(open) + b*z ; walk-forward (fit on earlier periods, score on the next)
    bl = {}
    d["Lo"] = M.logit(d.p_open.clip(1e-4, 1 - 1e-4))
    d["Lc"] = M.logit(d.p_close.clip(1e-4, 1 - 1e-4))
    d["p_blend"] = np.nan
    for lv in LEVELS:
        for train, test in ((["tune_2023"], "valid_2024"), (["tune_2023", "valid_2024"], "test_2025_26")):
            tr = d[d.period.isin(train) & (d.level == lv) & d.y.notna() & d.p_open.notna()]
            te = d[(d.period == test) & (d.level == lv) & d.p_open.notna()]
            b, se = logistic_fit(tr[["Lo", "z"]].values, tr.y.values)
            pb = M.sigmoid(te[["Lo", "z"]].values @ b)
            d.loc[te.index, "p_blend"] = pb
            tey = te.y.notna().values
            bl[f"{lv}|{test}"] = {"n_train": int(len(tr)), "w_open": float(b[0]), "w_model": float(b[1]), "se_open": float(se[0]), "se_model": float(se[1]),
                                  "n_test": int(tey.sum()), "ll_blend": float(M.logloss(te.y.values[tey], pb[tey]).mean()),
                                  "ll_open": float(M.logloss(te.y.values[tey], te.p_open.values[tey]).mean())}
        # weight on the model by variance tercile (all periods): does the market lose more where the graph is thin?
        a = d[(d.level == lv) & d.y.notna() & d.p_open.notna()].copy()
        a["vt"] = pd.qcut(a["var"], 3, labels=False)
        for q, g in a.groupby("vt"):
            b, se = logistic_fit(np.c_[g.Lo.values, g.d_hat.values], g.y.values)
            bl[f"{lv}|variance_tercile_{int(q)}"] = {"n": int(len(g)), "var_median": float(g["var"].median()), "w_open": float(b[0]), "w_model_plain_logit": float(b[1]), "se_model": float(se[1])}
    out["blend"] = bl

    # 5. does the model predict the move from open to close?
    mv = {}
    for lv in LEVELS:
        g = d[(d.period != "tune_2023") & (d.level == lv) & d.p_open.notna() & d.p_close.notna()]
        xg = (g.z - g.Lo).values
        yg = (g.Lc - g.Lo).values
        ok = np.isfinite(xg) & np.isfinite(yg)
        xg, yg = xg[ok], yg[ok]
        beta = float((xg * yg).sum() / (xg * xg).sum())
        res = yg - beta * xg
        mv[lv] = {"n": int(len(xg)), "slope": beta, "se": float(np.sqrt((res ** 2 * xg ** 2).sum()) / (xg * xg).sum()), "corr": float(np.corrcoef(xg, yg)[0, 1])}
    out["open_to_close_move_on_model_gap"] = mv

    # 6. betting the opening line (both sides considered), at the quoted Pinnacle opening odds
    bets = {}
    for src in ("p_blend", "p_u"):
        for per in ("valid_2024", "test_2025_26"):
            for lv in ["all"] + list(LEVELS):
                g = d[(d.period == per) & d.y.notna() & d[src].notna() & d.oa_open.notna()]
                if lv != "all":
                    g = g[g.level == lv]
                for thr in (0.0, 0.02, 0.05, 0.08):
                    ev_a = g[src] * g.oa_open - 1
                    ev_b = (1 - g[src]) * g.ob_open - 1
                    for side, ev, odds, win, pc in (("a", ev_a, g.oa_open, g.y, g.p_close), ("b", ev_b, g.ob_open, 1 - g.y, 1 - g.p_close)):
                        pass
                    take_a = (ev_a > thr) & (ev_a >= ev_b)
                    take_b = (ev_b > thr) & (ev_b > ev_a)
                    prof = np.r_[(g.y * g.oa_open - 1)[take_a].values, ((1 - g.y) * g.ob_open - 1)[take_b].values]
                    clv = np.r_[(g.p_close * g.oa_open - 1)[take_a].values, ((1 - g.p_close) * g.ob_open - 1)[take_b].values]
                    days = np.r_[g.day[take_a].values, g.day[take_b].values]
                    if len(prof) < 30:
                        continue
                    okc = np.isfinite(clv)
                    bets[f"{src}|{per}|{lv}|ev>{thr:.2f}"] = {"bets": int(len(prof)), "roi": float(prof.mean()), "roi_ci95": boot_ci(days, prof, np.ones(len(prof))),
                                                               "clv_vs_fair_close": float(clv[okc].mean()) if okc.any() else None, "n_clv": int(okc.sum())}
    out["bets_at_pinnacle_open"] = bets

    json.dump(out, open(ROOT / "reports" / "eval.json", "w"), indent=1)
    d[["match_id", "t", "tour", "tier", "level", "period", "y", "d_hat", "var", "z", "p", "p_u", "p_open", "p_close", "p_blend", "wa", "wb", "a_id", "b_id"]].to_parquet(
        ROOT / "data" / "derived" / "model_probs.parquet", index=False)
    for k in ("test_2025_26|all", "test_2025_26|ITF", "test_2025_26|Challenger", "test_2025_26|Tour", "valid_2024|all"):
        print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in sc[k].items()})
    print(json.dumps(out["blend"], indent=0)[:3000])
    print(json.dumps(out["open_to_close_move_on_model_gap"]))
    for k, v in bets.items():
        if "test" in k:
            print(k, v)


if __name__ == "__main__":
    main()
