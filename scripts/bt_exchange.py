"""Backtest the model against pre-match trades on tennis match-winner markets (Kalshi or Novig).

    python scripts/bt_exchange.py kalshi | novig


Every pre-match one-minute bar is read as "a taker backed player X at price P".  Two ways to trade it:
  taker  -- we do what the taker did (pay P plus slippage plus Kalshi's taker fee) when the model likes X by >= thr
  maker  -- we are the resting order the taker hit (we back the opponent at 1 - P, no fee on ITF / Challenger)
            when the model likes the opponent by >= thr
One bet per match and side: the capped, contract-weighted average of the qualifying bars.
Writes reports/<venue>_bt.json.
Fees: Kalshi takers pay 0.07*p*(1-p); Kalshi makers pay nothing on ITF/Challenger and 0.0175*p*(1-p) on tour events;
Novig charges nothing before the start.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import metrics as M   # noqa: E402

DER = ROOT / "data" / "derived"
THR = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15)
BAR_CAP, EVENT_CAP = 100.0, 500.0     # contracts we assume we could have had per bar / per match-side
RNG = np.random.default_rng(11)
VENUE = sys.argv[1] if len(sys.argv) > 1 else "kalshi"


def taker_fee(p):
    return 0.07 * p * (1 - p) if VENUE == "kalshi" else 0.0 * p


def maker_fee(p, level):
    return np.where((level == "Tour") & (VENUE == "kalshi"), 0.0175 * p * (1 - p), 0.0)


def boot(ev_num, ev_den, reps=1000):
    idx = RNG.integers(0, len(ev_num), size=(reps, len(ev_num)))
    r = ev_num[idx].sum(1) / ev_den[idx].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def aggregate(o, price_col, pay_col):
    """One bet per (event, side): capped contract-weighted price; returns stake, profit per event-side."""
    o = o.copy()
    o["w"] = np.minimum(o.contracts, BAR_CAP)
    o = o.sort_values("minute")
    cum = o.groupby(["event", "side_a"]).w.cumsum()
    o["w"] = np.clip(EVENT_CAP - (cum - o.w), 0, o.w)
    o = o[o.w > 0]
    o["stake"] = o.w * o[pay_col]
    o["profit"] = o.w * (o.win - o[pay_col])
    g = o.groupby(["event", "side_a"]).agg(stake=("stake", "sum"), profit=("profit", "sum"), w=("w", "sum"), avail=("contracts", "sum"),
                                           edge=("edge", "mean")).reset_index()
    return g


def sim(o, mode, thr, slip=0.0):
    """o: opportunity rows with p_x (model prob of the backed player), price, y_x, level."""
    if mode == "taker":
        pay = o.price + slip + taker_fee(o.price)
        edge = o.p_x - pay
        q = o[edge >= thr].assign(pay=pay[edge >= thr], edge=edge[edge >= thr], win=o.y_x[edge >= thr], side_a=o.backs_a[edge >= thr])
    else:   # maker: back the opponent at 1 - price
        pay = (1 - o.price) + maker_fee(o.price, o.level.values) + slip
        edge = (1 - o.p_x) - pay
        q = o[edge >= thr].assign(pay=pay[edge >= thr], edge=edge[edge >= thr], win=1 - o.y_x[edge >= thr], side_a=~o.backs_a[edge >= thr])
    if not len(q):
        return None
    g = aggregate(q, "price", "pay")
    if len(g) < 25:
        return {"bets": int(len(g))}
    return {"bets": int(len(g)), "staked": float(g.stake.sum()), "roi": float(g.profit.sum() / g.stake.sum()), "roi_ci95": boot(g.profit.values, g.stake.values),
            "roi_equal_weight": float((g.profit / g.stake).mean()), "mean_model_edge": float(g.edge.mean()),
            "median_contracts_available": float(g.avail.median())}


def main():
    ev = pd.read_parquet(DER / f"{VENUE}_events.parquet")
    op = pd.read_parquet(DER / f"{VENUE}_opps.parquet")
    mp = pd.read_parquet(DER / "model_probs.parquet")[["match_id", "p_u", "p", "var", "p_open", "p_close", "t", "wa", "wb"]]
    ev = ev.merge(mp, on="match_id", how="inner")
    ev = ev[ev.settle_a.notna()]
    o = op.merge(ev[["event", "level", "tour", "settle_a", "p_u", "var", "p_open", "p_close", "time_known", "t"]], on="event")
    o["p_x"] = np.where(o.backs_a, o.p_u, 1 - o.p_u)
    o["y_x"] = np.where(o.backs_a, o.settle_a, 1 - o.settle_a)
    # strict information rule: only bars after 00:00 UTC of the match's (UTC+3) calendar day -- every match the model
    # used (dated the day before or earlier) started at least three hours before that
    o["strict"] = o.minute.values >= o.t.values.astype("datetime64[D]")
    o["has_pin"] = o.p_open.notna()
    o["month"] = o.t.dt.strftime("%Y-%m")
    out = {"events_with_model_and_settlement": int(len(ev)), "events_with_prematch_trades": int(o.event.nunique()),
           "by_level": {k: int(v) for k, v in o.groupby("level").event.nunique().items()},
           "period": [str(o.t.min())[:10], str(o.t.max())[:10]], "bar_cap": BAR_CAP, "event_cap": EVENT_CAP}

    # --- 1. information share: (result - price) on (model - price), one row per match (player a's side)
    base = o[o.time_known & (o.lead_min >= 15)]
    info = {}
    o_a = base.assign(pa=np.where(base.backs_a, base.price, 1 - base.price), w=np.minimum(base.contracts, BAR_CAP))
    g = o_a.groupby("event").apply(lambda x: np.average(x.pa, weights=x.w), include_groups=False).rename("pa").reset_index().merge(
        ev[["event", "level", "settle_a", "p_u", "p", "var", "p_open", "p_close"]], on="event")
    g["has_pin"] = g.p_open.notna()
    g["vt"] = pd.qcut(g["var"], 3, labels=["low", "mid", "high"])

    def share(x, col="p_u"):
        dx = (x[col] - x.pa).values
        dy = (x.settle_a - x.pa).values
        b = (dx * dy).sum() / (dx * dx).sum()
        se = np.sqrt(((dy - b * dx) ** 2 * dx ** 2).sum()) / (dx * dx).sum()
        return {"n": int(len(x)), "beta": float(b), "se": float(se), "ll_model": float(M.logloss(x.settle_a, x[col]).mean()),
                "ll_exchange": float(M.logloss(x.settle_a, x.pa.clip(0.005, 0.995)).mean()), "mean_abs_gap": float(np.abs(dx).mean())}

    LV = [l for l in ["ITF", "Challenger", "Tour"] if (g.level == l).sum() > 200]
    for lv in LV:
        x = g[g.level == lv]
        info[lv] = share(x)
        for hp in (True, False):
            if (x.has_pin == hp).sum() > 200:
                info[f"{lv}|{'with' if hp else 'no'}_pinnacle_line"] = share(x[x.has_pin == hp])
        for vt in ("low", "mid", "high"):
            info[f"{lv}|variance_{vt}"] = share(x[x.vt == vt])
        xp = x[x.has_pin & x.p_close.notna()]
        if len(xp) > 200:   # how good is Kalshi against the Pinnacle close on the same matches
            info[f"{lv}|pinnacle_close_same_rows"] = {"n": int(len(xp)), "ll_exchange": float(M.logloss(xp.settle_a, xp.pa.clip(.005, .995)).mean()),
                                                      "ll_close": float(M.logloss(xp.settle_a, xp.p_close).mean()), "ll_model": float(M.logloss(xp.settle_a, xp.p_u).mean())}
    out["information_share"] = info

    # --- 2. threshold curves
    res = {}
    for lv in LV:
        ol = base[base.level == lv]
        for mode in ("taker", "maker"):
            for thr in THR:
                r = sim(ol, mode, thr, slip=0.01 if mode == "taker" else 0.0)
                if r:
                    res[f"{lv}|{mode}|thr{thr:.2f}"] = r
    out["threshold_curves"] = res

    # --- 2b. baselines: every pre-match trade regardless of the model, and the trades the model argues against
    bl = {}
    for lv in LV:
        ol = base[base.level == lv]
        for mode in ("taker", "maker"):
            r = sim(ol, mode, -9.0, slip=0.0)
            if r:
                bl[f"{lv}|{mode}|all trades, no model"] = r
            sl = 0.0
            pay = (ol.price + taker_fee(ol.price)) if mode == "taker" else ((1 - ol.price) + maker_fee(ol.price, ol.level.values))
            px = ol.p_x if mode == "taker" else 1 - ol.p_x
            for lo, hi, nm in ((-9, -0.06, "model against by 6c+"), (-0.06, 0.0, "model against by 0-6c"), (0.0, 0.06, "model for by 0-6c"), (0.06, 9, "model for by 6c+")):
                e = px - pay
                sub = ol[(e >= lo) & (e < hi)]
                r = sim(sub, mode, -9.0, slip=sl)
                if r:
                    bl[f"{lv}|{mode}|{nm}"] = r
    out["baselines"] = bl

    # --- 3. sensitivities at thr = 0.06 (ITF and Challenger)
    sens = {}
    for lv in LV:
        ol = o[o.level == lv]
        cases = {
            "base (time known, lead>=15m)": ol[ol.time_known & (ol.lead_min >= 15)],
            "strict info cutoff": ol[ol.time_known & (ol.lead_min >= 15) & ol.strict],
            "lead 15-60m": ol[ol.time_known & (ol.lead_min >= 15) & (ol.lead_min < 60)],
            "lead 1-6h": ol[ol.time_known & (ol.lead_min >= 60) & (ol.lead_min < 360)],
            "lead 6-36h": ol[ol.time_known & (ol.lead_min >= 360)],
            "lead>=60m only": ol[ol.time_known & (ol.lead_min >= 60)],
            "start time unknown (4.5h before close)": ol[~ol.time_known],
            "with Pinnacle line": ol[ol.time_known & (ol.lead_min >= 15) & ol.has_pin],
            "no Pinnacle line": ol[ol.time_known & (ol.lead_min >= 15) & ~ol.has_pin],
            "pure bars only": ol[ol.time_known & (ol.lead_min >= 15) & ol.pure],
            "men": ol[ol.time_known & (ol.lead_min >= 15) & (ol.tour == "atp")],
            "women": ol[ol.time_known & (ol.lead_min >= 15) & (ol.tour == "wta")],
        }
        months = sorted(ol.month.unique())
        half = months[len(months) // 2]
        cases["first half of period"] = ol[ol.time_known & (ol.lead_min >= 15) & (ol.month < half)]
        cases["second half of period"] = ol[ol.time_known & (ol.lead_min >= 15) & (ol.month >= half)]
        for name, sub in cases.items():
            for mode in ("taker", "maker"):
                r = sim(sub, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
                if r:
                    sens[f"{lv}|{mode}|{name}"] = r
        b = ol[ol.time_known & (ol.lead_min >= 15)]
        for slip in (0.0, 0.02, 0.03):
            r = sim(b, "taker", 0.06, slip=slip)
            if r:
                sens[f"{lv}|taker|slippage {slip:.2f}"] = r
        for slip in (0.01, 0.02):       # maker gets a price this much worse than the print
            r = sim(b, "maker", 0.06, slip=slip)
            if r:
                sens[f"{lv}|maker|price {slip:.2f} worse than print"] = r
        # plain (no uncertainty discount) probabilities
        b2 = b.merge(ev[["event", "p"]], on="event")
        b2["p_x"] = np.where(b2.backs_a, b2.p, 1 - b2.p)
        for mode in ("taker", "maker"):
            r = sim(b2, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
            if r:
                sens[f"{lv}|{mode}|plain probability (no uncertainty discount)"] = r
        # uncertainty filter: only matches whose effective-resistance variance is below the median
        med = ev[ev.level == lv]["var"].median()
        for nm, sub in (("variance below median", b[b["var"] <= med]), ("variance above median", b[b["var"] > med])):
            for mode in ("taker", "maker"):
                r = sim(sub, mode, 0.06, slip=0.01 if mode == "taker" else 0.0)
                if r:
                    sens[f"{lv}|{mode}|{nm}"] = r
        # by month
        for mth in months:
            r = sim(b[b.month == mth], "maker", 0.06)
            if r and r.get("roi") is not None:
                sens[f"{lv}|maker|month {mth}"] = {k: r[k] for k in ("bets", "roi")}
    out["sensitivity_thr0.06"] = sens
    json.dump(out, open(ROOT / "reports" / f"{VENUE}_bt.json", "w"), indent=1)
    print(json.dumps(out["information_share"], indent=0))
    for k, v in res.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    for k, v in sens.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    for k, v in bl.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
