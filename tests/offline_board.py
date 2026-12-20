"""End-to-end dry run of live/board.py without the network (needs the tennisModel clone for the raw Kalshi files).

Run 1 pretends it is 2026-12-15 12:00 UTC: every doubles market that closed after that is shown as active, with a
bid and ask made from its real pre-match trades.  Run 2 is 2026-12-17 03:00 UTC with the real results, and trades
rebuilt from the one-minute bars.  Checks that orders are logged once, graded, and that the files are written.
"""
import os
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live import board, sources   # noqa: E402

TENNIS = pathlib.Path(os.environ.get("TENNIS_REPO", ROOT.parent / "tennismodel"))
RAW = TENNIS / "data" / "raw" / "kalshi"


def main():
    full = pd.read_csv(RAW / "markets.csv.gz", low_memory=False, usecols=sources.KEEP + ["series_ticker"])
    full = full[full.series_ticker.isin(board.BOARD_SERIES)]
    bars = ds.dataset(str(RAW / "bars_1m")).to_table(columns=["ticker", "minute", "contracts", "taker_yes", "vwap"],
                                                     filter=pc.match_substring(pc.field("ticker"), "DOUBLES")).to_pandas()
    bars["minute"] = pd.to_datetime(bars.minute, utc=True).dt.tz_localize(None)
    t1 = pd.Timestamp("2026-12-15 12:00")
    closed = pd.to_datetime(full.close_time, utc=True, format="ISO8601").dt.tz_localize(None)
    fake = full.copy()
    later = (closed > t1) & (full.status == "finalized")
    pm = bars[bars.minute <= t1].sort_values("minute").groupby("ticker").vwap.last()
    v = pm.reindex(fake.ticker).values
    fake.loc[later, ["status", "result"]] = ["active", np.nan]
    fake.loc[later, "yes_bid_dollars"] = np.round(np.clip(v - 0.03, 0.01, 0.98), 2)[later.values]
    fake.loc[later, "yes_ask_dollars"] = np.round(np.clip(v + 0.03, 0.02, 0.99), 2)[later.values]
    fake.loc[later, "expected_expiration_time"] = (closed[later] + pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    fake = fake[(closed <= t1) | later]            # markets listed after t1 did not exist yet

    def trades(tk):
        b = bars[bars.ticker == tk]
        a = pd.DataFrame({"ts": b.minute.values, "p": b.vwap.values.astype(float), "q": b.taker_yes.values.astype(float), "taker_yes": True})
        n = pd.DataFrame({"ts": b.minute.values, "p": b.vwap.values.astype(float), "q": (b.contracts - b.taker_yes).values.astype(float), "taker_yes": False})
        return pd.concat([a[a.q > 0], n[n.q > 0]], ignore_index=True)

    tmp = pathlib.Path(tempfile.mkdtemp())
    board.BOARD, board.PAPER = tmp / "board", tmp / "paper"
    sources.update_valuebetennis = lambda out: {2026: "offline test"}
    sources.fetch_trades = trades
    sources.fetch_markets = lambda series: fake
    os.environ["BOARD_NOW"] = str(t1)
    board.main()
    o1 = pd.read_csv(tmp / "paper" / "orders.csv")
    sources.fetch_markets = lambda series: full
    os.environ["BOARD_NOW"] = "2026-12-17 03:00"
    board.main()
    o2 = pd.read_csv(tmp / "paper" / "orders.csv")
    print("\nrun 1 orders", len(o1), o1.kind.value_counts().to_dict())
    print("run 2 orders", len(o2), o2.status.value_counts().to_dict())
    g = o2[o2.status == "graded"]
    print(g.groupby("kind").agg(n=("order_id", "size"), filled=("filled", "sum"), pnl=("pnl_per_contract", "sum")).to_string())
    assert o1.order_id.is_unique and o2.order_id.is_unique
    assert set(o1.order_id) <= set(o2.order_id) and len(g) > 20
    print((tmp / "paper" / "summary.md").read_text()[:1500])
    print((tmp / "board" / "latest.md").read_text()[:2500])
    print("files:", sorted(p.name for p in (tmp / "board").rglob("*") if p.is_file()), sorted(p.name for p in (tmp / "paper").iterdir()))


if __name__ == "__main__":
    main()
