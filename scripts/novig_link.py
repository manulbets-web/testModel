"""Link Novig tennis moneyline markets to the match table and keep their pre-match taker trades.

Reads manulbets-web/tennisModel's data/raw/novig (TENNIS_REPO).  Writes data/derived/novig_events.parquet and
data/derived/novig_opps.parquet in the same layout as the Kalshi files.
"""
import glob
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D  # noqa: E402

TENNIS = pathlib.Path(os.environ.get("TENNIS_REPO", ROOT.parent / "tennismodel"))
RAW = TENNIS / "data" / "raw" / "novig"
ROUND_RX = re.compile(r"\s+(Round of \d+|(\d(st|nd|rd|th) )?Qualifying Round|Qualification|Quarter-?finals?|Semi-?finals?|Finals?|N/A)\s*$", re.I)


def key_name(n):
    t = D.norm_name(n).split()
    return (t[-1], t[0][0]) if t else ("", "")


def main():
    m = pd.read_csv(RAW / "history" / "markets.csv.gz", dtype=str)
    o = pd.read_csv(RAW / "history" / "outcomes.csv.gz", dtype=str)
    e = pd.read_csv(RAW / "history" / "events.csv.gz", dtype=str)
    e["start"] = pd.to_datetime(e.starts_utc, utc=True, errors="coerce").dt.tz_localize(None)
    parts = e.description.fillna("").str.split(" @ ", n=1, expand=True)
    e["away_name"] = parts[0].str.strip()
    e["home_name"] = parts[1].fillna("").map(lambda s: ROUND_RX.sub("", s).strip())
    m = m[(m.market_type == "MONEY") & (m.status == "SETTLED")]
    o = o[o.market_id.isin(m.market_id)]
    home = o[o.side == "HOME"].set_index("market_id")
    away = o[o.side == "AWAY"].set_index("market_id")
    mk = m.merge(e[["event_id", "start", "league", "home_name", "away_name"]], on="event_id")
    mk = mk[mk.market_id.isin(home.index) & mk.market_id.isin(away.index) & mk.start.notna()]
    mk["home_out"] = home.outcome_id.reindex(mk.market_id).values
    mk["away_out"] = away.outcome_id.reindex(mk.market_id).values
    hs = home.status.reindex(mk.market_id).values
    mk["home_win"] = np.where(hs == "WIN", 1.0, np.where(hs == "LOSS", 0.0, np.nan))
    mk["tour"] = mk.league.str.lower()

    mt = D.load()
    mt = mt[mt.t >= "2026-07-25"].reset_index(drop=True)
    t_utc = (mt.t.values - np.timedelta64(3, "h")).astype("datetime64[s]").astype("int64")
    rows = []
    for tour in ("atp", "wta"):
        sel = np.flatnonzero(mt.tour.values == tour)
        idx = {}
        for i in sel:
            ka, kb = key_name(mt.a_name.values[i]), key_name(mt.b_name.values[i])
            idx.setdefault(frozenset((ka[0], kb[0])), []).append((i, ka, kb))
        for r in mk[mk.tour == tour].itertuples():
            kh, kw = key_name(r.home_name), key_name(r.away_name)
            st = int(r.start.timestamp())
            best, bd, a_home = None, None, None
            for i, kA, kB in idx.get(frozenset((kh[0], kw[0])), []):
                if {kA, kB} != {kh, kw} or kh == kw:
                    continue
                d = abs(st - t_utc[i])
                tol = 6 * 3600 if mt.time_known.values[i] else 30 * 3600
                if d <= tol and (bd is None or d < bd):
                    best, bd, a_home = i, d, kA == kh
            if best is not None:
                rows.append({"market_id": r.market_id, "mi": best, "a_home": a_home})
    lk = pd.DataFrame(rows).merge(mk, on="market_id").drop_duplicates("mi")
    mm = mt.iloc[lk.mi.values]
    lk["match_id"] = mm.match_id.values
    lk["event"] = lk.market_id
    lk["out_a"] = np.where(lk.a_home, lk.home_out, lk.away_out)
    lk["out_b"] = np.where(lk.a_home, lk.away_out, lk.home_out)
    lk["settle_a"] = np.where(lk.a_home, lk.home_win, 1 - lk.home_win)
    lk["time_known"] = True          # Novig gives its own scheduled start
    tier = mm.tier.values
    lk["level"] = np.select([tier <= 1, tier == 2, tier == 3], ["ITF", "Challenger", "Tour"], "Other")
    lk["y_vbt"] = mm.y.values
    lk[["event", "tour", "level", "match_id", "out_a", "out_b", "start", "time_known", "settle_a", "y_vbt"]].to_parquet(
        ROOT / "data" / "derived" / "novig_events.parquet", index=False)
    print(f"Novig settled moneyline markets {len(mk):,}; linked {len(lk):,}")
    ok = lk.settle_a.notna() & lk.y_vbt.notna()
    print(lk.groupby("level").agg(n=("event", "size"), void=("settle_a", lambda s: s.isna().mean())).round(3), "agree with results:", round(float((lk.settle_a == lk.y_vbt)[ok].mean()), 4))

    side = pd.concat([pd.DataFrame({"outcomeId": lk.out_a, "event": lk.event, "backs_a": True}), pd.DataFrame({"outcomeId": lk.out_b, "event": lk.event, "backs_a": False})])
    st = lk.set_index("event").start
    parts = []
    for f in sorted(glob.glob(str(RAW / "trades" / "*.csv.gz"))):
        d = pd.read_csv(f, usecols=["timestamp", "outcomeId", "marketId", "tradeType", "legs", "cost", "qty", "side"])
        d = d[(d.side == "TAKER") & (d.tradeType == "STRAIGHT") & d.marketId.isin(lk.event)]
        if len(d):
            parts.append(d.merge(side, on="outcomeId"))
    t = pd.concat(parts, ignore_index=True)
    t["minute"] = pd.to_datetime(t.timestamp, utc=True, format="ISO8601").dt.tz_localize(None)
    t["lead_min"] = (st.reindex(t.event).values - t.minute.values) / np.timedelta64(1, "m")
    t = t[(t.lead_min >= 5) & (t.lead_min <= 36 * 60) & (t.qty > 0)]
    t["price"] = t.cost / t.qty
    t = t[(t.price > 0.005) & (t.price < 0.995)]
    out = t[["event", "minute", "lead_min", "backs_a", "price"]].assign(contracts=t.qty.values, pure=True)
    out.to_parquet(ROOT / "data" / "derived" / "novig_opps.parquet", index=False)
    print(f"pre-match taker trades {len(out):,} on {out.event.nunique():,} markets; staked ${t.cost.sum():,.0f}")


if __name__ == "__main__":
    main()
