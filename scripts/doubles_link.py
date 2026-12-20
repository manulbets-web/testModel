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
from graphbt.doubles_data import SERIES, build_events  # noqa: E402


def main():
    m = pd.read_csv(RAW / "markets.csv.gz", low_memory=False,
                    usecols=["ticker", "event_ticker", "series_ticker", "yes_sub_title", "title", "result", "status", "open_time", "close_time", "volume_fp"])
    ev = build_events(m, D.load())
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
