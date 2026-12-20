"""Backtest the doubles model against Kalshi's pre-match doubles trades.  Writes reports/doubles_bt.json.

Same reading of the tape as bt_exchange.py (taker = do what the taker did; maker = be the order the taker hit).
Timing: no start times exist for doubles, so "pre-match" is "at least 2.5 hours before the market closed"
(doubles matches last 1 to 1.5 hours).  Each trade is priced with the model state of the UTC day it was made on:
singles skills from matches dated before that day, doubles results from matches that closed before 00:00 UTC.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
NAME = sys.argv[1] if len(sys.argv) > 1 else "D1"
sys.argv = [sys.argv[0], "kalshi"]
import bt_exchange as B            # noqa: E402
from graphbt import data as D, metrics as M   # noqa: E402

B.maker_fee = lambda p, level: 0.0 * p        # every doubles series is on Kalshi's plain taker-fee schedule
DER = ROOT / "data" / "derived"
keep = lambda r, ks=("bets", "staked", "roi", "roi_ci95", "median_contracts_available"): {k: r[k] for k in ks if k in r}   # noqa: E731


def ols(x, y):
    b = (x * y).sum() / (x * x).sum()
    return float(b), float(np.sqrt(((y - b * x) ** 2 * x ** 2).sum()) / (x * x).sum())


def main():
    pr = pd.read_parquet(DER / f"dbl_preds_{NAME}.parquet")
    op = pd.read_parquet(DER / "dbl_opps.parquet")
    ev = pd.read_parquet(DER / "dbl_events.parquet")[["event", "day", "level", "tour", "settle_a", "closed", "vol"]]
    ev = ev[ev.settle_a.notna()]
    late = op[op.before_close_min < 150].merge(ev, on="event")      # 1 to 2.5 h before the close: mostly pre-match, some in play
    op = op[op.before_close_min >= 150]
    o = op.merge(ev, on="event")
    tday = ((o.minute.values.astype("datetime64[D]") - D.EPOCH) / np.timedelta64(1, "D")).astype(int)
    o["state"] = np.where(tday == o.day, "cur", np.where(tday == o.day - 1, "prev", "older"))
    n_all = len(o)
    o = o.merge(pr[["event", "state", "p_u", "p", "var", "n_known", "min_prior_matches", "singles_x"]], on=["event", "state"])
    o["p_x"] = np.where(o.backs_a, o.p_u, 1 - o.p_u)
    o["y_x"] = np.where(o.backs_a, o.settle_a, 1 - o.settle_a)
    o["month"] = o.closed.dt.strftime("%Y-%m")
    out = {"model": NAME, "taker_rows": int(n_all), "rows_with_a_same_day_or_previous_day_state": int(len(o)),
           "events": {k: int(v) for k, v in o.groupby("level").event.nunique().items()},
           "state_share": {k: float(v) for k, v in o.state.value_counts(normalize=True).items()},
           "period": [str(o.closed.min())[:10], str(o.closed.max())[:10]]}

    # one row per match: capped contract-weighted price of side a and the model price that went with those trades
    oa = o.assign(pa=np.where(o.backs_a, o.price, 1 - o.price), w=np.minimum(o.contracts, B.BAR_CAP))
    oa["wp"], oa["wm"], oa["wpl"] = oa.w * oa.pa, oa.w * oa.p_u, oa.w * oa.p
    g = oa.groupby("event").agg(wp=("wp", "sum"), wm=("wm", "sum"), wpl=("wpl", "sum"), w=("w", "sum"), contracts=("contracts", "sum"), level=("level", "first"), tour=("tour", "first"),
                                y=("settle_a", "first"), month=("month", "first"), var=("var", "first"), n_known=("n_known", "first"),
                                min_prior=("min_prior_matches", "first")).reset_index()
    g["pa"], g["pm"], g["ppl"] = g.wp / g.w, g.wm / g.w, g.wpl / g.w
    g["dx"], g["dy"] = g.pm - g.pa, g.y - g.pa

    def share(x):
        if len(x) < 100:
            return None
        b, se = ols(x.dx.values, x.dy.values)
        return {"n": int(len(x)), "share": b, "se": se, "ll_model": float(M.logloss(x.y, x.pm).mean()), "ll_kalshi": float(M.logloss(x.y, x.pa.clip(.005, .995)).mean()),
                "mean_abs_gap": float(np.abs(x.dx).mean()), "median_prematch_contracts": float(x.contracts.median())}

    info = {}
    for lv in ("ITF", "Challenger", "Tour"):
        x = g[g.level == lv]
        info[lv] = share(x)
        if lv != "ITF":
            continue
        for m_, xx in x.groupby("month"):
            info[f"ITF|month {m_}"] = share(xx)
        for t, xx in x.groupby("tour"):
            info[f"ITF|{'men' if t == 'atp' else 'women'}"] = share(xx)
        info["ITF|all four players have a singles record"] = share(x[x.n_known == 4])
        info["ITF|a player without a singles record"] = share(x[x.n_known < 4])
        x = x.assign(vt=pd.qcut(x["var"], 3, labels=["low", "mid", "high"]))
        for vt, xx in x.groupby("vt", observed=True):
            info[f"ITF|variance {vt} (median {xx['var'].median():.2f})"] = share(xx)
        info["ITF|every player has a doubles match on record"] = share(x[x.min_prior >= 1])
        info["ITF|a player with no doubles match on record"] = share(x[x.min_prior < 1])
        X = np.c_[x.dx.values, x.pa.values - 0.5]
        bb = np.linalg.solve(X.T @ X, X.T @ x.dy.values)
        r = x.dy.values - X @ bb
        xtxi = np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(xtxi @ ((X * (r ** 2)[:, None]).T @ X) @ xtxi))
        info["ITF|with favourite-longshot control"] = {"n": int(len(x)), "share": float(bb[0]), "se": float(se[0]), "flb_coef": float(bb[1]), "flb_se": float(se[1])}
        # blend: result ~ a*logit(price) + b*model logit, fitted Jul-Sep, scored Oct-Dec
        lp = M.logit(x.pa.clip(.02, .98))
        lm = M.logit(x.pm.clip(.02, .98))
        tr, te = (x.month <= "2026-09").values, (x.month >= "2026-10").values
        Xb = np.c_[lp.values, lm.values]
        coef = np.zeros(2)
        for _ in range(50):
            p = M.sigmoid(Xb[tr] @ coef)
            H = (Xb[tr] * (p * (1 - p))[:, None]).T @ Xb[tr]
            coef = coef + np.linalg.solve(H, Xb[tr].T @ (x.y.values[tr] - p))
        pb = M.sigmoid(Xb[te] @ coef)
        info["ITF|blend fitted Jul-Sep, scored Oct-Dec"] = {"w_price": float(coef[0]), "w_model": float(coef[1]), "n_test": int(te.sum()), "ll_blend": float(M.logloss(x.y.values[te], pb).mean()),
                                                           "ll_kalshi": float(M.logloss(x.y.values[te], x.pa.values[te].clip(.005, .995)).mean()), "ll_model": float(M.logloss(x.y.values[te], x.pm.values[te]).mean())}
    out["information_share"] = info

    res, bl, sens = {}, {}, {}
    for lv in ("ITF", "Challenger", "Tour"):
        ol = o[o.level == lv]
        for mode in ("maker", "taker"):
            for thr in B.THR:
                r = B.sim(ol, mode, thr, slip=0.01 if mode == "taker" else 0.0)
                if r and "roi" in r:
                    res[f"{lv}|{mode}|thr{thr:.2f}"] = r
            r = B.sim(ol, mode, -9.0)
            if r and "roi" in r:
                bl[f"{lv}|{mode}|all trades, no model"] = keep(r)
            pay = (ol.price + B.taker_fee(ol.price)) if mode == "taker" else (1 - ol.price)
            px = ol.p_x if mode == "taker" else 1 - ol.p_x
            e = px - pay
            for lo, hi, nm in ((-9, -0.06, "model against by 6c+"), (-0.06, 0.0, "model against by 0-6c"), (0.0, 0.06, "model for by 0-6c"), (0.06, 9, "model for by 6c+")):
                r = B.sim(ol[(e >= lo) & (e < hi)], mode, -9.0)
                if r and "roi" in r:
                    bl[f"{lv}|{mode}|{nm}"] = keep(r)
    out["threshold_curves"], out["baselines"] = res, bl

    ol = o[o.level == "ITF"]
    cases = {"base": ol, "at least 4 h before the close": ol[ol.before_close_min >= 240], "at least 6 h before the close": ol[ol.before_close_min >= 360],
             "within 6 h of listing": ol[ol.after_open_min <= 360], "trades on the day of the match only": ol[ol.state == "cur"], "trades on the day before only": ol[ol.state == "prev"],
             "bars with takers on one side only": ol[ol.pure], "men": ol[ol.tour == "atp"], "women": ol[ol.tour == "wta"],
             "all four players have a singles record": ol[ol.n_known == 4], "a player without a singles record": ol[ol.n_known < 4],
             "Jul-Sep (parameters were tuned on these months)": ol[ol.month <= "2026-09"], "Oct-Dec (not used for tuning)": ol[ol.month >= "2026-10"]}
    med = ol.drop_duplicates("event")["var"].median()
    cases["variance below median"] = ol[ol["var"] <= med]
    cases["variance above median"] = ol[ol["var"] > med]
    for nm, sub in cases.items():
        for mode in ("maker", "taker"):
            r = B.sim(sub, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
            if r and "roi" in r:
                sens[f"ITF|{mode}|{nm}"] = keep(r)
    lt = late[late.level == "ITF"].copy()
    td = ((lt.minute.values.astype("datetime64[D]") - D.EPOCH) / np.timedelta64(1, "D")).astype(int)
    lt["state"] = np.where(td == lt.day, "cur", np.where(td == lt.day - 1, "prev", "older"))
    lt = lt.merge(pr[["event", "state", "p_u"]], on=["event", "state"])
    lt["p_x"] = np.where(lt.backs_a, lt.p_u, 1 - lt.p_u)
    lt["y_x"] = np.where(lt.backs_a, lt.settle_a, 1 - lt.settle_a)
    for nm, sub in (("2 to 2.5 h before the close (not in the headline)", lt[lt.before_close_min >= 120]), ("1.5 to 2 h before the close (some in play)", lt[(lt.before_close_min >= 90) & (lt.before_close_min < 120)]),
                    ("1 to 1.5 h before the close (many in play)", lt[lt.before_close_min < 90])):
        for mode in ("maker", "taker"):
            r = B.sim(sub, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
            ra = B.sim(sub, mode, -9.0)
            if r and "roi" in r:
                sens[f"ITF|{mode}|{nm}"] = dict(keep(r), roi_all_trades=ra["roi"])
    # day-clustered interval for the headline (matches on one day share players)
    for nm, sub in (("whole period", ol), ("Oct-Dec", ol[ol.month >= "2026-10"])):
        for mode in ("maker", "taker"):
            pay = (1 - sub.price) if mode == "maker" else (sub.price + 0.01 + B.taker_fee(sub.price))
            px = (1 - sub.p_x) if mode == "maker" else sub.p_x
            q = sub[(px - pay) >= 0.06].assign(pay=pay, win=(1 - sub.y_x) if mode == "maker" else sub.y_x, side_a=(~sub.backs_a) if mode == "maker" else sub.backs_a, edge=px - pay)
            gg = B.aggregate(q, "price", "pay").merge(ev[["event", "day"]], on="event").groupby("day")[["profit", "stake"]].sum()
            idx = B.RNG.integers(0, len(gg), size=(2000, len(gg)))
            rr = gg.profit.values[idx].sum(1) / gg.stake.values[idx].sum(1)
            sens[f"ITF|{mode}|{nm}, interval clustered by day"] = {"days": int(len(gg)), "roi": float(gg.profit.sum() / gg.stake.sum()), "roi_ci95": [float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))]}
    for slip in (0.01, 0.02, 0.03):
        sens[f"ITF|maker|price {slip:.2f} worse than print"] = keep(B.sim(ol, "maker", 0.06, slip=slip))
    for slip in (0.0, 0.02, 0.03):
        sens[f"ITF|taker|slippage {slip:.2f}"] = keep(B.sim(ol, "taker", 0.06, slip=slip))
    o2 = ol.assign(p_x=np.where(ol.backs_a, ol.p, 1 - ol.p))
    for mode in ("maker", "taker"):
        sens[f"ITF|{mode}|plain probability (no uncertainty discount)"] = keep(B.sim(o2, mode, 0.06, slip=0.01 if mode == "taker" else 0.0))
    for mth, x in ol.groupby("month"):
        for mode in ("maker", "taker"):
            r = B.sim(x, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
            if r and "roi" in r:
                sens[f"ITF|{mode}|month {mth}"] = keep(r)
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0)):
        for mode in ("maker", "taker"):
            pay = (1 - ol.price) if mode == "maker" else ol.price
            sub = ol[(pay >= lo) & (pay < hi)]
            ra, rm = B.sim(sub, mode, -9.0), B.sim(sub, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
            if ra and rm and "roi" in ra and "roi" in rm:
                sens[f"ITF|{mode}|price paid {lo:.1f}-{hi:.1f}"] = dict(keep(rm), roi_all_trades=ra["roi"])
    out["sensitivity_itf_thr0.06"] = sens
    json.dump(out, open(ROOT / "reports" / f"doubles_bt{'' if NAME == 'D1' else '_' + NAME}.json", "w"), indent=1)

    f = lambda v: {a: (round(b, 4) if isinstance(b, float) else ([round(x, 3) for x in b] if isinstance(b, list) else b)) for a, b in v.items()} if v else v   # noqa: E731
    print({k: out[k] for k in ("taker_rows", "rows_with_a_same_day_or_previous_day_state", "events", "state_share", "period")})
    for k, v in info.items():
        print(f"{k:<58}", f(v))
    for k, v in res.items():
        print(f"{k:<28}", f(keep(v)))
    for k, v in bl.items():
        print(f"{k:<44}", f(v))
    for k, v in sens.items():
        print(f"{k:<62}", f(v))


if __name__ == "__main__":
    main()
