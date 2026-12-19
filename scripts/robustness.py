"""Checks on the Kalshi ITF result: is it favourite-longshot bias in disguise, where does it live, is it fading?

Writes reports/robustness.json.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = [sys.argv[0], "kalshi"]
import bt_exchange as B            # noqa: E402
from graphbt import metrics as M   # noqa: E402

DER = ROOT / "data" / "derived"


def ols(X, y):
    """OLS with heteroskedasticity-robust standard errors."""
    b = np.linalg.solve(X.T @ X, X.T @ y)
    r = y - X @ b
    xtxi = np.linalg.inv(X.T @ X)
    V = xtxi @ ((X * (r ** 2)[:, None]).T @ X) @ xtxi
    return b, np.sqrt(np.diag(V))


def main():
    ev = pd.read_parquet(DER / "kalshi_events.parquet")
    op = pd.read_parquet(DER / "kalshi_opps.parquet")
    mp = pd.read_parquet(DER / "model_probs.parquet")[["match_id", "p_u", "p", "var", "p_open", "p_close", "t", "wa", "wb"]]
    com = pd.read_parquet(DER / "match_community.parquet")
    ev = ev.merge(mp, on="match_id").merge(com, on="match_id", how="left")
    ev = ev[ev.settle_a.notna()]
    o = op.merge(ev[["event", "level", "tour", "settle_a", "p_u", "var", "p_open", "time_known", "t", "community_rel"]], on="event")
    o["p_x"] = np.where(o.backs_a, o.p_u, 1 - o.p_u)
    o["y_x"] = np.where(o.backs_a, o.settle_a, 1 - o.settle_a)
    o["has_pin"] = o.p_open.notna()
    o["month"] = o.t.dt.strftime("%Y-%m")
    base = o[o.time_known & (o.lead_min >= 15)]
    out = {}

    # one row per match: capped, contract-weighted pre-match price of player a
    oa = base.assign(pa=np.where(base.backs_a, base.price, 1 - base.price), w=np.minimum(base.contracts, B.BAR_CAP))
    g = oa.groupby("event").apply(lambda x: np.average(x.pa, weights=x.w), include_groups=False).rename("pa").reset_index().merge(
        ev[["event", "level", "settle_a", "p_u", "var", "p_open", "t", "community_rel", "wa", "wb"]], on="event")
    g["has_pin"] = g.p_open.notna()
    g["month"] = g.t.dt.strftime("%Y-%m")
    g["dx"] = g.p_u - g.pa
    g["dy"] = g.settle_a - g.pa
    itf = g[g.level == "ITF"]

    # 1. favourite-longshot control: dy ~ b*dx + c*(pa - .5)
    flb = {}
    for nm, x in (("ITF all", itf), ("ITF no Pinnacle line", itf[~itf.has_pin]), ("ITF with Pinnacle line", itf[itf.has_pin])):
        b1, s1 = ols(x[["dx"]].values, x.dy.values)
        X = np.c_[x.dx.values, x.pa.values - 0.5]
        b2, s2 = ols(X, x.dy.values)
        flb[nm] = {"n": int(len(x)), "beta_alone": float(b1[0]), "se_alone": float(s1[0]), "beta_with_flb_control": float(b2[0]), "se": float(s2[0]),
                   "flb_coef": float(b2[1]), "flb_se": float(s2[1]), "corr_dx_price": float(np.corrcoef(x.dx, x.pa - 0.5)[0, 1])}
    out["favourite_longshot_control"] = flb

    # 2. information share by month, by community relation, by variance tercile, by experience
    def beta(x):
        if len(x) < 150:
            return None
        b, s = ols(x[["dx"]].values, x.dy.values)
        return {"n": int(len(x)), "beta": float(b[0]), "se": float(s[0]), "mean_abs_gap": float(np.abs(x.dx).mean())}

    out["beta_by_month_itf"] = {m: {"all": beta(x), "no_line": beta(x[~x.has_pin]), "share_no_line": float((~x.has_pin).mean())} for m, x in itf.groupby("month")}
    out["beta_by_community_itf"] = {k: {"all": beta(x), "no_line": beta(x[~x.has_pin])} for k, x in itf.groupby("community_rel")}
    nl = itf[~itf.has_pin].copy()
    nl["vt"] = pd.qcut(nl["var"], 3, labels=["low", "mid", "high"])
    out["beta_by_variance_itf_no_line"] = {k: dict(beta(x) or {}, var_median=float(x["var"].median())) for k, x in nl.groupby("vt", observed=True)}
    nl["min_w"] = np.minimum(nl.wa, nl.wb)
    nl["exp"] = pd.cut(nl.min_w, [-1, 2, 8, 1e9], labels=["less-known player has <2 weighted matches", "2-8", ">8"])
    out["beta_by_experience_itf_no_line"] = {str(k): beta(x) for k, x in nl.groupby("exp", observed=True)}

    # 3. maker and taker by price paid (is it just selling longshots?)
    pb = {}
    b_itf = base[base.level == "ITF"]
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0)):
        for mode in ("maker", "taker"):
            pay = (1 - b_itf.price) if mode == "maker" else b_itf.price
            sub = b_itf[(pay >= lo) & (pay < hi)]
            r_all = B.sim(sub, mode, -9.0)
            r_mod = B.sim(sub, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
            pb[f"{mode}|price paid {lo:.1f}-{hi:.1f}"] = {"all_trades": {k: r_all[k] for k in ("bets", "roi", "roi_ci95")} if r_all and "roi" in r_all else None,
                                                         "model_for_6c+": {k: r_mod[k] for k in ("bets", "roi", "roi_ci95")} if r_mod and "roi" in r_mod else None}
    out["itf_by_price_paid"] = pb

    # 4. the proposed rule (ITF, no Pinnacle line, maker) by threshold and by month
    nlb = b_itf[~b_itf.has_pin]
    rule = {}
    for thr in B.THR:
        for mode in ("maker", "taker"):
            r = B.sim(nlb, mode, thr, slip=0.01 if mode == "taker" else 0.0)
            if r and "roi" in r:
                rule[f"{mode}|thr{thr:.2f}"] = r
    for mth, x in nlb.groupby("month"):
        r = B.sim(x, "maker", 0.06)
        if r and "roi" in r:
            rule[f"maker|thr0.06|month {mth}"] = {k: r[k] for k in ("bets", "staked", "roi", "roi_ci95")}
    for nm, x in (("within community", nlb[nlb.community_rel == "within"]), ("cross community", nlb[nlb.community_rel == "cross"]), ("a player unseen at snapshot", nlb[nlb.community_rel == "unseen"])):
        r = B.sim(x, "maker", 0.06)
        if r and "roi" in r:
            rule[f"maker|thr0.06|{nm}"] = {k: r[k] for k in ("bets", "staked", "roi", "roi_ci95")}
    r = B.sim(nlb, "maker", -9.0)
    rule["maker|all trades, no model"] = {k: r[k] for k in ("bets", "staked", "roi", "roi_ci95")}
    r = B.sim(nlb, "taker", -9.0)
    rule["taker|all trades, no model"] = {k: r[k] for k in ("bets", "staked", "roi", "roi_ci95")}
    for slip in (0.01, 0.02):
        r = B.sim(nlb, "maker", 0.06, slip=slip)
        rule[f"maker|thr0.06|price {slip:.2f} worse than print"] = {k: r[k] for k in ("bets", "staked", "roi", "roi_ci95")}
    out["rule_itf_no_line"] = rule

    # 5. walk-forward shrinkage: beta fitted on earlier months, applied to the next (ITF no line), P&L at the average pre-match price
    months = sorted(nl.month.unique())
    wf = []
    for i in range(2, len(months)):
        tr = nl[nl.month < months[i]]
        te = nl[nl.month == months[i]]
        b, s = ols(tr[["dx"]].values, tr.dy.values)
        e = b[0] * te.dx
        take = np.abs(e) >= 0.02
        side = np.sign(te.dx[take])
        pnl = side * te.dy[take]
        stake = np.where(side > 0, te.pa[take], 1 - te.pa[take])
        wf.append({"month": months[i], "beta_from_earlier_months": float(b[0]), "bets": int(take.sum()), "roi_at_avg_price": float(pnl.sum() / stake.sum()) if take.sum() else None})
    out["walk_forward_shrunk_rule_itf_no_line"] = wf
    json.dump(out, open(ROOT / "reports" / "robustness.json", "w"), indent=1)
    print(json.dumps(out, indent=0)[:9000])


if __name__ == "__main__":
    main()
