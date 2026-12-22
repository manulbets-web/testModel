"""Paper-trading board for Kalshi ITF and Challenger doubles.

One run:
  1. refresh the singles results (Valuebetennis) and fit the singles model on everything in them
  2. pull Kalshi's doubles markets (settled ones are the model's doubles history, active ones are the board)
  3. fit the doubles pair-graph model and price every active match
  4. write board/latest.md and board/latest.csv
  5. log paper orders (paper/orders.csv) and grade the ones whose match has settled

Nothing here places an order.  A "paper order" is a line in a file.

Rules of the paper record (the same conventions as the backtest in scripts/bt_doubles.py):
  taker order  when model probability - (best ask + Kalshi's taker fee) >= EDGE; one per match and side
  maker order  a resting bid at model probability - EDGE (rounded down to the cent), logged the first time a
               match is seen; it counts as filled if, after it was logged, a taker sold that side at or below
               the bid (or bought the other side at or above 1 - bid)
  an order only counts if it was logged at least PRE_H hours before the market closed, because Kalshi gives
  no start time for doubles; anything later is discarded when graded
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D, metrics as M                      # noqa: E402
from graphbt.doubles import DCfg, DoublesEngine                   # noqa: E402
from graphbt.doubles_data import COLS, SERIES, build_events       # noqa: E402
from graphbt.engine import Config, Engine                         # noqa: E402
from live import sources                                          # noqa: E402

SINGLES_CFG = dict(tau_s=0.0, newton=1, tau_p=1.2, tau_p_low=2.5, half_life=480, sigma_m=0.15, q_m=0.015)
DOUBLES_CFG = dict(beta=0.45, tau=0.6, tau_u=2.0)
BOARD_SERIES = ["KXITFDOUBLES", "KXITFWDOUBLES", "KXATPCHALLENGERDOUBLES"]
EDGE = 0.06          # minimum model edge, in dollars per $1 contract
PRE_H = 2.5          # an order must be logged this long before the market closes to count
EXP_COEF = 0.242     # log-odds per unit of the doubles-experience gap; fitted on Aug-Sep 2026 and frozen (funModel, team_familiarity)
EXP_LAG_D = 7        # experience counts weeks of doubles that ended at least this many days before the match was listed
SOON_H = 6.0         # a match Kalshi expects to be over within this many hours is listed apart ("may have started")
BOARD, PAPER = ROOT / "board", ROOT / "paper"
ORDER_COLS = ["order_id", "logged_utc", "event", "side", "pair", "opponent", "level", "kind", "price", "fee", "model_p", "edge", "var",
              "best_bid", "best_ask", "ask_size", "expected_end_utc", "n_known", "min_prior_matches", "ticker_side", "ticker_other",
              "status", "closed_utc", "won", "filled", "pnl_per_contract"]
SIGHT_COLS = ["event", "first_seen_utc", "level", "pair_a", "pair_b", "mid_a", "model_p_a", "var", "status", "closed_utc", "a_won", "model_p_a_exp", "exp_gap"]


def taker_fee(p):
    return 0.07 * p * (1 - p)


def now_utc() -> pd.Timestamp:
    v = os.environ.get("BOARD_NOW")
    return pd.Timestamp(v) if v else pd.Timestamp(dt.datetime.now(dt.timezone.utc).replace(tzinfo=None))


def singles_skills(mt: pd.DataFrame, t_star: int) -> pd.DataFrame:
    out = []
    for tour in ("atp", "wta"):
        m = mt[mt.tour == tour].reset_index(drop=True)
        e = Engine(m, Config(**SINGLES_CFG))
        e.fit(len(m), int(m.day.max()), iters=8)
        out.append(pd.DataFrame({"id": e.ids, "tour": tour, "day": t_star, "theta": e.theta[: e.P]}))
    return pd.concat(out, ignore_index=True)


def experience_gap(ev: pd.DataFrame, target: pd.DataFrame, now: pd.Timestamp) -> np.ndarray:
    """log(1 + weeks of doubles played by pair A's players) - the same for pair B, per row of target.

    A week counts for a player if he or she had a doubles match on Kalshi that closed in it, and the week is
    earlier than the one EXP_LAG_D days before this match was listed.  Entering counts, winning does not.
    Forward test of funModel's team_familiarity finding; it does not change any paper order."""
    wk = lambda t: pd.to_datetime(t).values.astype("datetime64[D]").astype(int) // 7       # noqa: E731
    played = ev[ev.closed.notna() & (ev.closed <= now)]
    weeks = {}
    for c in ("a1_key", "a2_key", "b1_key", "b2_key"):
        for k, w in zip(played[c].values, wk(played.closed)):
            weeks.setdefault(k, set()).add(int(w))
    weeks = {k: np.array(sorted(v)) for k, v in weeks.items()}
    cut = wk(target.opened - pd.Timedelta(days=EXP_LAG_D))
    n = lambda k, w: int(np.searchsorted(weeks[k], w, side="left")) if k in weeks else 0   # noqa: E731
    return np.array([np.log1p(n(a1, w) + n(a2, w)) - np.log1p(n(b1, w) + n(b2, w))
                     for a1, a2, b1, b2, w in zip(target.a1_key, target.a2_key, target.b1_key, target.b2_key, cut)])


def num(s):
    return pd.to_numeric(s, errors="coerce")


TEXT_COLS = {"order_id", "logged_utc", "event", "side", "pair", "opponent", "level", "kind", "expected_end_utc", "ticker_side", "ticker_other", "status",
             "closed_utc", "first_seen_utc", "pair_a", "pair_b"}


def read_csv(path, cols):
    """A paper file with fixed columns; text columns stay text even while they are still empty."""
    if path.exists() and path.stat().st_size > 0:
        d = pd.read_csv(path, dtype={c: "object" for c in cols if c in TEXT_COLS})
        for c in cols:
            if c not in d:
                d[c] = np.nan
        d = d[cols]
    else:
        d = pd.DataFrame(columns=cols)
    for c in cols:
        d[c] = d[c].astype("object" if c in TEXT_COLS else "float64")
    return d


def main():
    now = now_utc()
    stamp = now.strftime("%Y-%m-%dT%H:%MZ")
    BOARD.mkdir(exist_ok=True)
    PAPER.mkdir(exist_ok=True)
    notes = []

    # ---- 1. singles (refreshed into a scratch copy: the committed files stay as the backtest used them)
    scratch = pathlib.Path(tempfile.mkdtemp()) / "valuebetennis"
    shutil.copytree(D.VBT, scratch)
    D.VBT = scratch
    vbt = sources.update_valuebetennis(scratch)
    notes.append("Singles results: " + "; ".join(f"{y}: {v}" for y, v in vbt.items()))
    mt = D.build()
    last_single = mt.t.max()
    today = int((now.to_datetime64().astype("datetime64[D]") - D.EPOCH) / np.timedelta64(1, "D"))
    t_star = today + 1            # state day: every doubles match settled up to now counts as "before"
    th = singles_skills(mt, t_star)

    # ---- 2. Kalshi doubles markets: committed history + whatever the API serves now
    hist = pd.read_csv(ROOT / "data" / "raw" / "kalshi_doubles" / "markets_hist.csv.gz", low_memory=False)
    live = sources.fetch_markets(BOARD_SERIES)
    if not len(live):
        raise SystemExit("Kalshi returned no doubles markets; nothing written")
    mk = pd.concat([live, hist[~hist.ticker.isin(live.ticker)]], ignore_index=True)
    mk = mk[mk.series_ticker.isin(BOARD_SERIES)]
    ev = build_events(mk[COLS], mt, statuses=tuple(mk.status.dropna().unique()))
    st = mk.groupby("event_ticker").status.agg(lambda s: "active" if (s == "active").all() else "other")
    ev["active"] = ev.event.map(st).eq("active") & ev.settle_a.isna()
    settled = ev[ev.settle_a.notna() & (ev.closed <= now)].copy()
    openev = ev[ev.active].copy()
    openev["day"] = t_star
    notes.append(f"Doubles history: {len(settled):,} settled matches, latest closed {settled.closed.max():%Y-%m-%d %H:%M} UTC. Active matches: {len(openev)}.")

    # ---- 3. doubles model
    rows = []
    for tour in ("atp", "wta"):
        e = pd.concat([settled[settled.tour == tour], openev[openev.tour == tour]], ignore_index=True)
        e["pa"] = np.nan
        if not (e.day == t_star).any():
            continue
        eng = DoublesEngine(e, th[th.tour == tour], DCfg(**DOUBLES_CFG))
        d, lu, known, s, hi = eng.fit(t_star)
        r = np.flatnonzero(eng.day == t_star)
        dd, var = eng.predict(r, d, lu)
        n_prior = np.bincount(eng.idx[:hi].ravel(), minlength=eng.P)
        ix = eng.idx[r]
        rows.append(pd.DataFrame({"event": e.event.values[r], "d_hat": dd, "var": var, "n_known": known[ix].sum(1), "min_prior_matches": n_prior[ix].min(1)}))
    if not rows:
        (BOARD / "latest.md").write_text(f"# Doubles board\n\nRun {stamp}. No active doubles matches on Kalshi.\n\n" + "\n".join("* " + n for n in notes) + "\n")
        print("no active matches")
        return
    pr = pd.concat(rows, ignore_index=True)
    pr["z"] = pr.d_hat / np.sqrt(1 + np.pi * pr["var"] / 8)
    pr["p_a"] = M.sigmoid(pr.z)
    pr["p_a_lo"] = M.sigmoid((pr.d_hat - np.sqrt(pr["var"])) / np.sqrt(1 + np.pi * pr["var"] / 8))
    pr["p_a_hi"] = M.sigmoid((pr.d_hat + np.sqrt(pr["var"])) / np.sqrt(1 + np.pi * pr["var"] / 8))
    b = openev.merge(pr, on="event")
    b["exp_gap"] = experience_gap(ev, b, now)
    b["p_a_exp"] = M.sigmoid(M.logit(b.p_a.clip(1e-4, 1 - 1e-4)) + EXP_COEF * b.exp_gap)
    q = mk.set_index("ticker")
    for side, tk in (("a", "tk_a"), ("b", "tk_b")):
        other = "tk_b" if side == "a" else "tk_a"
        yb, ya = num(q.yes_bid_dollars.reindex(b[tk]).values), num(q.yes_ask_dollars.reindex(b[tk]).values)
        ob, oa = num(q.yes_bid_dollars.reindex(b[other]).values), num(q.yes_ask_dollars.reindex(b[other]).values)
        ya = np.where((ya > 0) & (ya < 1), ya, np.nan)
        yb = np.where((yb > 0) & (yb < 1), yb, np.nan)
        via_other_ask = np.where((ob > 0) & (ob < 1), 1 - ob, np.nan)      # buying NO on the other pair's market
        via_other_bid = np.where((oa > 0) & (oa < 1), 1 - oa, np.nan)
        b[f"ask_{side}"] = np.fmin(ya, via_other_ask)
        b[f"bid_{side}"] = np.fmax(yb, via_other_bid)
        b[f"ask_size_{side}"] = num(q.yes_ask_size_fp.reindex(b[tk]).values)
    b["p_b"] = 1 - b.p_a
    for side in ("a", "b"):
        p = b[f"p_{side}"]
        b[f"take_edge_{side}"] = p - (b[f"ask_{side}"] + taker_fee(b[f"ask_{side}"]))
        b[f"rest_{side}"] = np.clip(np.floor((p - EDGE) * 100 + 1e-9) / 100, 0.0, 0.98)
    exp = pd.to_datetime(q.expected_expiration_time.reindex(b.tk_a).values, utc=True, errors="coerce").tz_localize(None)
    b["expected_end"] = exp
    b["hours_to_expected_end"] = (exp - now) / np.timedelta64(1, "h")
    b["soon"] = ~(b.hours_to_expected_end > SOON_H)
    b["pair_a"] = b.a1 + " / " + b.a2
    b["pair_b"] = b.b1 + " / " + b.b2
    b["namesakes"] = (b[[c + "_nc" for c in ("a1", "a2", "b1", "b2")]] > 1).sum(axis=1)
    b["best_edge"] = b[["take_edge_a", "take_edge_b"]].max(axis=1)
    b = b.sort_values(["soon", "best_edge"], ascending=[True, False]).reset_index(drop=True)
    keep = ["event", "series", "level", "tour", "pair_a", "pair_b", "p_a", "p_a_lo", "p_a_hi", "p_a_exp", "exp_gap", "var", "bid_a", "ask_a", "bid_b", "ask_b", "take_edge_a", "take_edge_b",
            "rest_a", "rest_b", "ask_size_a", "ask_size_b", "n_known", "min_prior_matches", "namesakes", "expected_end", "hours_to_expected_end", "soon", "opened", "tk_a", "tk_b", "vol"]
    b[keep].to_csv(BOARD / "latest.csv", index=False)
    (BOARD / "history").mkdir(exist_ok=True)
    b[keep].assign(run_utc=stamp).to_csv(BOARD / "history" / f"{now:%Y-%m-%d_%H%M}.csv", index=False)

    # ---- 5a. log paper orders
    orders = read_csv(PAPER / "orders.csv", ORDER_COLS)
    sights = read_csv(PAPER / "sightings.csv", SIGHT_COLS)
    have = set(zip(orders.event, orders.side, orders.kind))
    seen = set(sights.event)
    new_o, new_s = [], []
    for r in b.itertuples():
        mid = np.nanmean([r.bid_a, r.ask_a]) if np.isfinite(r.bid_a) and np.isfinite(r.ask_a) else np.nan
        if r.event not in seen and np.isfinite(mid):
            new_s.append({"event": r.event, "first_seen_utc": stamp, "level": r.level, "pair_a": r.pair_a, "pair_b": r.pair_b, "mid_a": round(mid, 4),
                          "model_p_a": round(r.p_a, 4), "var": round(r.var, 4), "status": "open",
                          "model_p_a_exp": round(r.p_a_exp, 4), "exp_gap": round(r.exp_gap, 4)})
        for side in ("a", "b"):
            p = r.p_a if side == "a" else 1 - r.p_a
            ask, bid = getattr(r, f"ask_{side}"), getattr(r, f"bid_{side}")
            base = {"logged_utc": stamp, "event": r.event, "side": side, "pair": r.pair_a if side == "a" else r.pair_b, "opponent": r.pair_b if side == "a" else r.pair_a,
                    "level": r.level, "model_p": round(p, 4), "var": round(r.var, 4), "best_bid": bid, "best_ask": ask, "ask_size": getattr(r, f"ask_size_{side}"),
                    "expected_end_utc": str(r.expected_end)[:16], "n_known": r.n_known, "min_prior_matches": r.min_prior_matches,
                    "ticker_side": r.tk_a if side == "a" else r.tk_b, "ticker_other": r.tk_b if side == "a" else r.tk_a, "status": "open"}
            edge = getattr(r, f"take_edge_{side}")
            if np.isfinite(edge) and edge >= EDGE and (r.event, side, "taker") not in have:
                new_o.append(dict(base, order_id=f"{r.event}|{side}|taker", kind="taker", price=ask, fee=round(taker_fee(ask), 4), edge=round(edge, 4)))
            rest = getattr(r, f"rest_{side}")
            if rest >= 0.02 and (not np.isfinite(ask) or rest < ask) and (r.event, side, "maker") not in have:
                new_o.append(dict(base, order_id=f"{r.event}|{side}|maker", kind="maker", price=rest, fee=0.0, edge=round(p - rest, 4)))
    def add(old, rows, cols):
        if not rows:
            return old
        d = pd.DataFrame(rows).reindex(columns=cols)
        for c in cols:
            d[c] = d[c].astype("object" if c in TEXT_COLS else "float64")
        return d if not len(old) else pd.concat([old, d], ignore_index=True)

    orders = add(orders, new_o, ORDER_COLS)
    sights = add(sights, new_s, SIGHT_COLS)

    # ---- 5b. grade what has settled
    res = ev.set_index("event")
    graded_now = 0
    trade_cache = {}

    def trades_of(tk):
        if tk not in trade_cache:
            try:
                trade_cache[tk] = sources.fetch_trades(tk)
            except Exception as e:      # a failed pull leaves the order open for the next run
                print("trades", tk, str(e)[:120], flush=True)
                trade_cache[tk] = None
        return trade_cache[tk]

    for i in orders.index[orders.status == "open"]:
        o = orders.loc[i]
        if o.event not in res.index:
            continue
        e = res.loc[o.event]
        if e.active or e.closed > now:
            continue
        orders.loc[i, "closed_utc"] = f"{e.closed:%Y-%m-%dT%H:%MZ}"
        logged = pd.Timestamp(o.logged_utc.replace("Z", ""))
        if not np.isfinite(e.settle_a):
            orders.loc[i, "status"] = "void"
            continue
        if logged > e.closed - pd.Timedelta(hours=PRE_H):
            orders.loc[i, "status"] = "discarded"       # logged too close to the match to be sure it was pre-match
            continue
        won = e.settle_a if o.side == "a" else 1 - e.settle_a
        orders.loc[i, "won"] = won
        if o.kind == "taker":
            orders.loc[i, ["filled", "pnl_per_contract", "status"]] = [1, round(won - o.price - o.fee, 4), "graded"]
            graded_now += 1
            continue
        t1, t2 = trades_of(o.ticker_side), trades_of(o.ticker_other)
        if t1 is None or t2 is None:
            continue
        end = e.closed - pd.Timedelta(hours=PRE_H)
        f1 = t1[(t1.ts >= logged) & (t1.ts <= end) & ~t1.taker_yes & (t1.p <= o.price + 1e-9)]
        f2 = t2[(t2.ts >= logged) & (t2.ts <= end) & t2.taker_yes & (t2.p >= 1 - o.price - 1e-9)]
        filled = int(len(f1) + len(f2) > 0)
        orders.loc[i, ["filled", "pnl_per_contract", "status"]] = [filled, round(won - o.price, 4) if filled else 0.0, "graded"]
        graded_now += 1
    for i in sights.index[sights.status == "open"]:
        s_ = sights.loc[i]
        if s_.event in res.index:
            e = res.loc[s_.event]
            if not e.active and e.closed <= now:
                first = pd.Timestamp(str(s_.first_seen_utc).replace("Z", ""))
                ok = np.isfinite(e.settle_a) and first <= e.closed - pd.Timedelta(hours=PRE_H)
                sights.loc[i, ["status", "closed_utc", "a_won"]] = ["graded" if ok else "discarded", f"{e.closed:%Y-%m-%dT%H:%MZ}", e.settle_a if ok else np.nan]
    orders.to_csv(PAPER / "orders.csv", index=False)
    sights.to_csv(PAPER / "sightings.csv", index=False)

    # ---- paper summary
    g = orders[orders.status == "graded"].copy()
    lines = ["# Paper record: Kalshi doubles", "", f"Updated {stamp}. Per $1 contract; one taker and one maker order per match and side; minimum edge {EDGE * 100:.0f} cents.",
             f"Orders logged less than {PRE_H} hours before the market closed are discarded, as in the backtest.", "",
             f"Orders logged: {len(orders)} (open {int((orders.status == 'open').sum())}, graded {len(g)}, discarded {int((orders.status == 'discarded').sum())}, void {int((orders.status == 'void').sum())}).", ""]
    if len(g):
        g["month"] = g.logged_utc.str[:7]
        lines += ["| Month | Kind | Orders | Filled | Won | Staked $ | Profit $ | Return on stake |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (mth, kind), x in list(g.groupby(["month", "kind"])) + [(("all", k), x) for k, x in g.groupby("kind")]:
            f = x[x.filled == 1]
            stake = (f.price + f.fee).sum()
            lines.append(f"| {mth} | {kind} | {len(x)} | {len(f)} | {int(f.won.sum())} | {stake:.2f} | {f.pnl_per_contract.sum():+.2f} | {(100 * f.pnl_per_contract.sum() / stake if stake else 0):+.1f}% |")
        lines.append("")
    sg = sights[sights.status == "graded"]
    if len(sg) >= 30:
        dx, dy = (sg.model_p_a - sg.mid_a).values.astype(float), (sg.a_won - sg.mid_a).values.astype(float)
        beta = (dx * dy).sum() / (dx * dx).sum()
        se = np.sqrt(((dy - beta * dx) ** 2 * dx ** 2).sum()) / (dx * dx).sum()
        lines += [f"Information share on {len(sg)} graded matches (result - price on model - price, price = mid when first seen): **{beta:+.2f} ± {se:.2f}**. "
                  "The backtest had +0.49 ± 0.04; zero means the price already knows what the model knows.", "",
                  f"Log loss on those matches: model {M.logloss(sg.a_won.astype(float), sg.model_p_a.astype(float)).mean():.4f}, Kalshi mid {M.logloss(sg.a_won.astype(float), sg.mid_a.astype(float).clip(.01, .99)).mean():.4f}.", ""]
    else:
        lines += [f"Information share: {len(sg)} graded matches so far; reported from 30.", ""]
    sx = sg[sg.model_p_a_exp.notna()]
    if len(sx) >= 30:
        y = sx.a_won.astype(float)
        la, lb = M.logloss(y, sx.model_p_a.astype(float)), M.logloss(y, sx.model_p_a_exp.astype(float))
        d = np.asarray(lb - la, dtype=float)
        lines += [f"Forward test of the doubles-experience term ({len(sx)} graded matches, coefficient frozen at {EXP_COEF}): log loss with the term {lb.mean():.4f}, "
                  f"without {la.mean():.4f}; difference {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} (negative favours the term). It does not affect the paper orders.", ""]
    else:
        lines += [f"Forward test of the doubles-experience term: {len(sx)} graded matches so far; reported from 30.", ""]
    (PAPER / "summary.md").write_text("\n".join(lines) + "\n")

    # ---- 4. the board
    et = (now.tz_localize("UTC").tz_convert("America/New_York")).strftime("%a %d %b %Y, %H:%M ET")

    def cents(x):
        return "–" if not np.isfinite(x) else f"{100 * x:.0f}"

    def row(r):
        acts = []
        for side, nm in (("a", r.pair_a), ("b", r.pair_b)):
            e_ = getattr(r, f"take_edge_{side}")
            if np.isfinite(e_) and e_ >= EDGE:
                acts.append(f"**take {nm} at {cents(getattr(r, f'ask_{side}'))}** (edge {100 * e_:.0f})")
        flags = []
        if r.n_known < 4:
            flags.append(f"{4 - r.n_known} player(s) without a singles record")
        if r.min_prior_matches < 1:
            flags.append("a player with no doubles on record")
        if r.namesakes:
            flags.append(f"{r.namesakes} name(s) with namesakes")
        return (f"| {r.pair_a} v {r.pair_b} | {r.level} {'M' if r.tour == 'atp' else 'W'} | {100 * r.p_a:.0f}% ({100 * r.p_a_lo:.0f}–{100 * r.p_a_hi:.0f}) | {100 * r.p_a_exp:.0f}% | "
                f"{cents(r.bid_a)} / {cents(r.ask_a)} | {cents(r.bid_b)} / {cents(r.ask_b)} | {cents(r.rest_a)} / {cents(r.rest_b)} | {'; '.join(acts) or '–'} | "
                f"{'' if not np.isfinite(r.hours_to_expected_end) else f'{r.hours_to_expected_end:.0f} h'} | {'; '.join(flags)} |")

    head = ["| Match (pair A v pair B) | Level | Model: A wins (band) | With doubles experience | A: bid / ask | B: bid / ask | Rest a bid at A / B | Take now | Kalshi expects it over in | Notes |", "|---|---|---:|---:|---:|---:|---:|---|---:|---|"]
    pre, soon = b[~b.soon], b[b.soon]
    md = ["# Doubles board", "", f"Run {et} ({stamp}). Paper only: nothing here places an order.", ""]
    md += ["* " + n for n in notes]
    md += [f"* Latest singles match in the results file: {last_single:%Y-%m-%d}. New paper orders this run: {len(new_o)}; graded this run: {graded_now}. Paper record: [paper/summary.md](../paper/summary.md).", "",
           "Prices are cents per $1 contract. \"Rest a bid\" is the model's probability minus 6 cents: the most to bid for that pair as a resting order. "
           "\"Take now\" appears when the best ask plus Kalshi's taker fee is at least 6 cents under the model. The band is the model's probability one standard deviation either way. \"With doubles experience\" shifts the model toward the pair whose players have entered doubles in more weeks; it is logged as a forward test and drives no order.", "",
           f"## Pre-match ({len(pre)})", ""] + (head + [row(r) for r in pre.itertuples()] if len(pre) else ["None."])
    md += ["", f"## May have started ({len(soon)})", "", f"Kalshi expects these to be over within {SOON_H:.0f} hours, or gives no time. Kalshi publishes no start time for doubles, so treat these prices as possibly in play.", ""]
    md += (head + [row(r) for r in soon.itertuples()] if len(soon) else ["None."])
    (BOARD / "latest.md").write_text("\n".join(md) + "\n")
    json.dump({"run_utc": stamp, "active": int(len(b)), "pre_match": int(len(pre)), "new_orders": len(new_o), "graded_now": graded_now,
               "settled_history": int(len(settled)), "latest_single": str(last_single)[:10], "valuebetennis": {str(k): v for k, v in vbt.items()}},
              open(BOARD / "last_run.json", "w"), indent=1)
    print("\n".join(md[:8]))
    print(f"active {len(b)}, pre-match {len(pre)}, new paper orders {len(new_o)}, graded {graded_now}")


if __name__ == "__main__":
    main()
