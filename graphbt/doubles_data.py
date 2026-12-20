"""Kalshi doubles markets -> one row per match, with the players mapped to singles identities.

Used by scripts/doubles_link.py (history, from the tennisModel files) and by live/board.py (the API).
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from . import data as D

SERIES = {"KXITFDOUBLES": ("atp", "ITF"), "KXITFWDOUBLES": ("wta", "ITF"), "KXATPCHALLENGERDOUBLES": ("atp", "Challenger"),
          "KXATPDOUBLES": ("atp", "Tour"), "KXWTADOUBLES": ("wta", "Tour")}
COLS = ["ticker", "event_ticker", "series_ticker", "yes_sub_title", "title", "result", "status", "open_time", "close_time", "volume_fp"]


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



def build_events(m: pd.DataFrame, mt: pd.DataFrame, statuses=("finalized",)) -> pd.DataFrame:
    """m: Kalshi market rows (COLS).  mt: the singles match table.  One row per two-market doubles event."""
    m = m[m.series_ticker.isin(SERIES) & m.status.isin(statuses)].copy()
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
    return ev
