"""Link Kalshi match-winner events to the match table and keep their pre-match trades.

Reads the raw Kalshi files collected in manulbets-web/tennisModel (path in TENNIS_REPO) and writes
  data/derived/kalshi_events.parquet   one row per linked event (match)
  data/derived/kalshi_opps.parquet     one row per pre-match one-minute bar, turned into
                                       "a taker backed player X at price P for C contracts"
"""
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D  # noqa: E402

TENNIS = pathlib.Path(os.environ.get("TENNIS_REPO", ROOT.parent / "tennismodel"))
RAW = TENNIS / "data" / "raw" / "kalshi"
SERIES = {"KXITFMATCH": ("atp", "ITF"), "KXITFWMATCH": ("wta", "ITF"),
          "KXATPCHALLENGERMATCH": ("atp", "Challenger"), "KXWTACHALLENGERMATCH": ("wta", "Challenger"),
          "KXATPMATCH": ("atp", "Tour"), "KXWTAMATCH": ("wta", "Tour")}
VBT_UTC_OFFSET_H = 3          # Valuebetennis times are UTC+3 (tennisModel docs/DATA_SOURCES.md)
MAX_LEAD_H = 36               # keep bars up to this long before the start
UNKNOWN_START_BEFORE_CLOSE_H = 4.5


def key_name(n):
    t = D.norm_name(n).split()
    return (t[-1], t[0][0]) if t else ("", "")


def main():
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False,
                    usecols=["ticker", "event_ticker", "series_ticker", "yes_sub_title", "result", "status", "open_time",
                             "close_time", "settlement_value_dollars", "volume_fp"])
    m = m[m.series_ticker.isin(SERIES) & (m.status == "finalized")].copy()
    m["closed"] = pd.to_datetime(m.close_time, utc=True, errors="coerce").dt.tz_localize(None)
    m["opened"] = pd.to_datetime(m.open_time, utc=True, errors="coerce").dt.tz_localize(None)
    ev = []
    for et, g in m.groupby("event_ticker"):
        if len(g) != 2:
            continue
        r = g.iloc[0], g.iloc[1]
        ev.append({"event": et, "series": r[0].series_ticker, "tk1": r[0].ticker, "tk2": r[1].ticker,
                   "n1": r[0].yes_sub_title, "n2": r[1].yes_sub_title, "res1": r[0].result, "res2": r[1].result,
                   "sv1": r[0].settlement_value_dollars, "closed": g.closed.max(), "opened": g.opened.min(),
                   "vol": g.volume_fp.sum()})
    ev = pd.DataFrame(ev)
    ev = ev[ev.closed.notna()]
    ev["tour"] = ev.series.map(lambda s: SERIES[s][0])
    ev["level"] = ev.series.map(lambda s: SERIES[s][1])
    n_events = len(ev)

    mt = D.load()
    mt = mt[mt.t >= "2025-07-01"].reset_index(drop=True)
    t_utc = (mt.t.values - np.timedelta64(VBT_UTC_OFFSET_H, "h")).astype("datetime64[s]").astype("int64")
    rows = []
    for tour in ("atp", "wta"):
        sel = np.flatnonzero(mt.tour.values == tour)
        idx = {}
        ka = [key_name(x) for x in mt.a_name.values[sel]]
        kb = [key_name(x) for x in mt.b_name.values[sel]]
        for j, i in enumerate(sel):
            idx.setdefault(frozenset((ka[j][0], kb[j][0])), []).append((i, ka[j], kb[j]))
        for r in ev[ev.tour == tour].itertuples():
            k1, k2 = key_name(r.n1), key_name(r.n2)
            end = int(r.closed.timestamp())
            best, bd, a1 = None, None, None
            for i, kA, kB in idx.get(frozenset((k1[0], k2[0])), []):
                if {kA, kB} != {k1, k2} or k1 == k2:
                    continue
                d = end - t_utc[i]
                if -6 * 3600 <= d <= 36 * 3600 and (bd is None or abs(d - 2 * 3600) < bd):
                    best, bd, a1 = i, abs(d - 2 * 3600), kA == k1
            if best is not None:
                rows.append({"event": r.event, "mi": best, "a_is_1": a1})
    lk = pd.DataFrame(rows).merge(ev, on="event")
    lk = lk.sort_values("vol", ascending=False).drop_duplicates("mi")        # one event per match
    mm = mt.iloc[lk.mi.values]
    lk["match_id"] = mm.match_id.values
    lk["time_known"] = mm.time_known.values
    start = mm.t.values - np.timedelta64(VBT_UTC_OFFSET_H, "h")
    dur = mm.dur_min.values
    # start: recorded time if known; else Kalshi close minus duration (if recorded) or a conservative 4.5 h
    alt = lk.closed.values - np.where(np.isfinite(dur), (dur * 60).astype("timedelta64[s]") + np.timedelta64(30, "m"),
                                      np.timedelta64(int(UNKNOWN_START_BEFORE_CLOSE_H * 60), "m"))
    lk["start"] = np.where(lk.time_known.values, start, alt)
    lk["tk_a"] = np.where(lk.a_is_1, lk.tk1, lk.tk2)
    lk["tk_b"] = np.where(lk.a_is_1, lk.tk2, lk.tk1)
    res_a = np.where(lk.a_is_1, lk.res1, lk.res2)
    lk["settle_a"] = np.where(res_a == "yes", 1.0, np.where(res_a == "no", 0.0, np.nan))   # nan: void / fair-value settlement
    lk["y_vbt"] = mm.y.values
    lk["gap_h"] = (lk.closed.values - lk.start.values) / np.timedelta64(1, "h")
    keep = ["event", "series", "tour", "level", "match_id", "tk_a", "tk_b", "opened", "start", "closed", "time_known",
            "settle_a", "y_vbt", "vol", "gap_h"]
    lk = lk[keep].reset_index(drop=True)
    lk.to_parquet(ROOT / "data" / "derived" / "kalshi_events.parquet", index=False)
    print(f"events {n_events:,}; linked {len(lk):,}")
    print(lk.groupby(["level", "tour"]).agg(n=("event", "size"), time_known=("time_known", "mean"),
                                           agree=("settle_a", lambda s: np.nanmean((s == lk.loc[s.index, "y_vbt"])[s.notna() & lk.loc[s.index, "y_vbt"].notna()])),
                                           void=("settle_a", lambda s: s.isna().mean())).round(3))
    print("close - start (h), time known:", lk[lk.time_known].gap_h.quantile([.01, .05, .25, .5, .75, .95, .99]).round(2).to_dict())

    # ---- pre-match bars -> taker opportunities
    side = pd.concat([pd.DataFrame({"ticker": lk.tk_a, "event": lk.event, "is_a": True}),
                      pd.DataFrame({"ticker": lk.tk_b, "event": lk.event, "is_a": False})])
    st = lk.set_index("event").start
    op = lk.set_index("event").opened
    parts = []
    for frag in ds.dataset(str(RAW / "bars_1m")).get_fragments():
        b = frag.to_table(columns=["ticker", "minute", "contracts", "taker_yes", "vwap", "n"]).to_pandas()
        b = b.merge(side, on="ticker")
        if not len(b):
            continue
        b["minute"] = pd.to_datetime(b.minute, utc=True).dt.tz_localize(None)
        s = st.reindex(b.event).values
        lead = (s - b.minute.values) / np.timedelta64(1, "m")
        b["lead_min"] = lead
        b = b[(lead >= 5) & (lead <= MAX_LEAD_H * 60)]
        parts.append(b)
    b = pd.concat(parts, ignore_index=True)
    ty = b.taker_yes.values
    tn = b.contracts.values - ty
    # a yes-taker on X's market backs X at vwap; a no-taker on X's market backs the opponent at 1 - vwap
    o1 = pd.DataFrame({"event": b.event.values, "minute": b.minute.values, "lead_min": b.lead_min.values, "backs_a": b.is_a.values,
                       "price": b.vwap.values, "contracts": ty, "pure": tn == 0})
    o2 = pd.DataFrame({"event": b.event.values, "minute": b.minute.values, "lead_min": b.lead_min.values, "backs_a": ~b.is_a.values,
                       "price": 1 - b.vwap.values, "contracts": tn, "pure": ty == 0})
    o = pd.concat([o1[o1.contracts > 0], o2[o2.contracts > 0]], ignore_index=True)
    o = o[(o.price > 0.005) & (o.price < 0.995)]
    o.to_parquet(ROOT / "data" / "derived" / "kalshi_opps.parquet", index=False)
    print(f"pre-match taker rows {len(o):,} on {o.event.nunique():,} events; contracts {o.contracts.sum():,.0f}")


if __name__ == "__main__":
    main()
