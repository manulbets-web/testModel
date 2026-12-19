"""Kalshi doubles match-winner events: pairs, results, pre-match trades, and the players' singles identities.

Reads the raw Kalshi files in manulbets-web/tennisModel (TENNIS_REPO).  Writes
  data/derived/dbl_events.parquet   one row per doubles match (side a chosen by a hash of the event ticker)
  data/derived/dbl_opps.parquet     pre-match one-minute bars as "a taker backed side X at price P"
Players are mapped to Valuebetennis singles IDs by name (surname-only names are common at ITF level);
a player with no singles record keeps a name key of his own.
"""
import os
import pathlib
import sys
import zlib

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D  # noqa: E402

TENNIS = pathlib.Path(os.environ.get("TENNIS_REPO", ROOT.parent / "tennismodel"))
RAW = TENNIS / "data" / "raw" / "kalshi"
SERIES = {"KXITFDOUBLES": ("atp", "ITF"), "KXITFWDOUBLES": ("wta", "ITF"), "KXATPCHALLENGERDOUBLES": ("atp", "Challenger"),
          "KXATPDOUBLES": ("atp", "Tour"), "KXWTADOUBLES": ("wta", "Tour")}


def resolve(names_days, tour, mt):
    """Map (name string, day) -> singles player id.  Returns dict name -> (id or None, n_candidates)."""
    m = mt[mt.tour == tour]
    ids = np.concatenate([m.a_id.values, m.b_id.values])
    nm = np.concatenate([m.a_name.values, m.b_name.values])
    dy = np.concatenate([m.day.values, m.day.values])
    df = pd.DataFrame({"id": ids, "name": nm, "day": dy})
    pl = df.groupby("id").agg(name=("name", "first"), n=("day", "size")).reset_index()
    pl["tok"] = pl.name.map(lambda s: tuple(D.norm_name(s).split()))
    days = df.groupby("id").day.apply(np.sort).to_dict()
    by_last = {}
    for r in pl.itertuples():
        if r.tok:
            by_last.setdefault(r.tok[-1], []).append(r)
    by_any = {}
    for r in pl.itertuples():
        for t in r.tok[:-1]:
            by_any.setdefault(t, []).append(r)
    out = {}
    for name, g in names_days.groupby("name"):
        q = tuple(D.norm_name(name).split())
        if not q:
            out[name] = (None, 0)
            continue
        cand = [r for r in by_last.get(q[-1], []) if r.tok[-len(q):] == q]
        if not cand and len(q) >= 2:          # "Given Surname" against "Given Middle Surname", or a dropped second surname
            cand = [r for r in by_last.get(q[-1], []) if r.tok[0] == q[0]]
            if not cand:
                cand = [r for r in by_any.get(q[-1], []) if r.tok[0] == q[0] or q[0] in r.tok]
        if not cand:
            out[name] = (None, 0)
            continue
        d0 = g.day.median()
        # nearest singles activity to the doubles dates decides between namesakes
        best = sorted(cand, key=lambda r: (np.abs(days[r.id] - d0).min(), -r.n))
        gap = np.abs(days[best[0].id] - d0).min()
        out[name] = (int(best[0].id) if gap <= 400 else None, len(cand))
    return out


def main():
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False,
                    usecols=["ticker", "event_ticker", "series_ticker", "yes_sub_title", "title", "result", "status", "open_time", "close_time", "volume_fp"])
    m = m[m.series_ticker.isin(SERIES) & (m.status == "finalized")].copy()
    m["closed"] = pd.to_datetime(m.close_time, utc=True, format="ISO8601").dt.tz_localize(None)
    m["opened"] = pd.to_datetime(m.open_time, utc=True, format="ISO8601").dt.tz_localize(None)
    rows = []
    for et, g in m.groupby("event_ticker"):
        if len(g) != 2:
            continue
        g = g.sort_values("ticker")
        flip = zlib.crc32(et.encode()) & 1
        a, b = (g.iloc[1], g.iloc[0]) if flip else (g.iloc[0], g.iloc[1])
        pa, pb = [x.strip() for x in str(a.yes_sub_title).split(" / ")], [x.strip() for x in str(b.yes_sub_title).split(" / ")]
        if len(pa) != 2 or len(pb) != 2:
            continue
        res = 1.0 if a.result == "yes" and b.result == "no" else 0.0 if a.result == "no" and b.result == "yes" else np.nan
        ttl = a.title if " vs " in str(a.title) else b.title
        rows.append({"event": et, "series": a.series_ticker, "tk_a": a.ticker, "tk_b": b.ticker, "a1": pa[0], "a2": pa[1], "b1": pb[0], "b2": pb[1],
                     "settle_a": res, "opened": g.opened.min(), "closed": g.closed.max(), "vol": g.volume_fp.sum(), "title": ttl})
    ev = pd.DataFrame(rows)
    ev["tour"] = ev.series.map(lambda s: SERIES[s][0])
    ev["level"] = ev.series.map(lambda s: SERIES[s][1])
    ev["day"] = ((ev.closed.values.astype("datetime64[D]") - D.EPOCH) / np.timedelta64(1, "D")).astype(int)
    ev = ev.sort_values(["closed", "event"]).reset_index(drop=True)

    mt = D.load()
    for tour in ("atp", "wta"):
        e = ev[ev.tour == tour]
        nd = pd.concat([e[[c, "day"]].rename(columns={c: "name"}) for c in ("a1", "a2", "b1", "b2")])
        mp = resolve(nd, tour, mt)
        for c in ("a1", "a2", "b1", "b2"):
            ev.loc[e.index, c + "_id"] = [mp[n][0] if mp[n][0] is not None else np.nan for n in e[c]]
            ev.loc[e.index, c + "_nc"] = [mp[n][1] for n in e[c]]
    # sisters and other same-name partners must not collapse into one player
    for x, y in (("a1", "a2"), ("b1", "b2")):
        same = ev[x + "_id"].notna() & (ev[x + "_id"] == ev[y + "_id"])
        ev.loc[same, y + "_id"] = np.nan
        ev.loc[same, y] = ev.loc[same, y] + " (2)"
    for c in ("a1", "a2", "b1", "b2"):
        ev[c + "_key"] = np.where(ev[c + "_id"].notna(), "id:" + ev[c + "_id"].fillna(0).astype(int).astype(str), "nm:" + ev.tour + ":" + ev[c].map(D.norm_name))
    ev.to_parquet(ROOT / "data" / "derived" / "dbl_events.parquet", index=False)
    print(f"doubles events {len(ev):,}; settled yes/no {int(ev.settle_a.notna().sum()):,}")
    matched = pd.concat([ev[c + "_id"].notna() for c in ("a1", "a2", "b1", "b2")], axis=1)
    amb = pd.concat([ev[c + "_nc"] > 1 for c in ("a1", "a2", "b1", "b2")], axis=1)
    ev["all4"] = matched.all(axis=1)
    print(ev.assign(m=matched.mean(axis=1), amb=amb.mean(axis=1)).groupby(["level", "tour"]).agg(
        n=("event", "size"), players_matched=("m", "mean"), all_four=("all4", "mean"), namesakes=("amb", "mean"), med_vol=("vol", "median"),
        dur_listed_h=("closed", lambda s: ((s - ev.loc[s.index, "opened"]) / np.timedelta64(1, "h")).median())).round(3).to_string())
    keys = pd.unique(ev[[c + "_key" for c in ("a1", "a2", "b1", "b2")]].values.ravel())
    print("distinct players", len(keys), "with a singles id", sum(k.startswith("id:") for k in keys))

    side = pd.concat([pd.DataFrame({"ticker": ev.tk_a, "event": ev.event, "is_a": True}), pd.DataFrame({"ticker": ev.tk_b, "event": ev.event, "is_a": False})])
    b = ds.dataset(str(RAW / "bars_1m")).to_table(columns=["ticker", "minute", "contracts", "taker_yes", "vwap"],
                                                  filter=pc.match_substring(pc.field("ticker"), "DOUBLES")).to_pandas()
    b = b.merge(side, on="ticker").merge(ev[["event", "opened", "closed"]], on="event")
    b["minute"] = pd.to_datetime(b.minute, utc=True).dt.tz_localize(None)
    b["before_close_min"] = (b.closed - b.minute) / np.timedelta64(1, "m")
    b["after_open_min"] = (b.minute - b.opened) / np.timedelta64(1, "m")
    b = b[b.before_close_min >= 60]             # kept from 1 h before the close; the backtest treats only >= 2.5 h as pre-match
    ty, tn = b.taker_yes.values, b.contracts.values - b.taker_yes.values
    base = dict(event=b.event.values, minute=b.minute.values, before_close_min=b.before_close_min.values, after_open_min=b.after_open_min.values)
    o1 = pd.DataFrame(dict(base, backs_a=b.is_a.values, price=b.vwap.values, contracts=ty, pure=tn == 0))
    o2 = pd.DataFrame(dict(base, backs_a=~b.is_a.values, price=1 - b.vwap.values, contracts=tn, pure=ty == 0))
    o = pd.concat([o1[o1.contracts > 0], o2[o2.contracts > 0]], ignore_index=True)
    o = o[(o.price > 0.005) & (o.price < 0.995)]
    o.to_parquet(ROOT / "data" / "derived" / "dbl_opps.parquet", index=False)
    pm = o[o.before_close_min >= 150]
    print(f"taker rows at least 2.5 h before the close: {len(pm):,} on {pm.event.nunique():,} events; contracts {pm.contracts.sum():,.0f}; rows from 1 h before: {len(o):,}")
    print((ev.closed - ev.opened).div(np.timedelta64(1, "h")).quantile([.05, .25, .5, .75, .95]).round(1).to_dict())


if __name__ == "__main__":
    main()
