"""Live inputs for the board.  Runs on a GitHub Actions runner; no keys are needed.

* Kalshi public market data (markets with their best bid and ask, and trades).
* Valuebetennis yearly result files (CC BY 4.0) for the singles model.

The request helper and both fetchers follow manulbets-web/tennisModel (tennis/http.py, scrapers/kalshi.py,
scrapers/results.py): one request at a time, a fixed delay, Retry-After honoured, a 403 never retried around.
"""
from __future__ import annotations

import datetime as dt
import io
import pathlib
import time

import pandas as pd
import requests

API = "https://api.elections.kalshi.com/trade-api/v2"
VBT = "https://www.valuebetennis.com"
UA = "testModel-research/0.1 (github.com/manulbets-web; research) python-requests"
KEEP = ["ticker", "event_ticker", "yes_sub_title", "title", "result", "status", "open_time", "close_time", "volume_fp",
        "yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars", "no_ask_dollars", "last_price_dollars",
        "yes_bid_size_fp", "yes_ask_size_fp", "occurrence_datetime", "expected_expiration_time"]


class Blocked(RuntimeError):
    pass


class Http:
    def __init__(self, delay=0.15, timeout=40, tries=6):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Accept": "application/json, */*"})
        self.delay, self.timeout, self.tries, self._last = delay, timeout, tries, 0.0

    def get(self, url, **kw):
        r = None
        for attempt in range(self.tries + 1):
            wait = self.delay - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.s.get(url, timeout=self.timeout, **kw)
            except requests.RequestException:
                if attempt == self.tries:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            self._last = time.time()
            if r.status_code == 429 and attempt < self.tries:
                time.sleep(min(float(r.headers.get("Retry-After") or 10), 120))
                continue
            if r.status_code >= 500 and attempt < self.tries:
                time.sleep(5 * (attempt + 1))
                continue
            break
        if r.status_code == 403:
            raise Blocked(f"403 at {url}")
        return r


def _paged(http, path, key, params, limit=1000):
    out, cursor = [], None
    while True:
        p = dict(params, limit=limit)
        if cursor:
            p["cursor"] = cursor
        r = http.get(f"{API}{path}", params=p)
        if r.status_code == 404:
            return out
        if r.status_code >= 400:
            raise RuntimeError(f"{path} {params} -> {r.status_code}: {r.text[:200]}")
        j = r.json()
        out += j.get(key) or []
        cursor = j.get("cursor")
        if not cursor or not j.get(key):
            return out


def fetch_markets(series: list[str]) -> pd.DataFrame:
    """Every market of the given series that Kalshi still serves (live tier, then the historical tier)."""
    http = Http()
    rows = []
    for t in series:
        live = _paged(http, "/markets", "markets", {"series_ticker": t})
        try:
            hist = _paged(http, "/historical/markets", "markets", {"series_ticker": t})
        except RuntimeError as e:
            print("historical markets:", str(e)[:160], flush=True)
            hist = []
        for m in live + hist:
            rows.append({**{k: m.get(k) for k in KEEP}, "series_ticker": t})
        print(f"{t}: {len(live)} live, {len(hist)} historical markets", flush=True)
    d = pd.DataFrame(rows)
    return d.drop_duplicates("ticker", keep="first") if len(d) else d


def fetch_trades(ticker: str) -> pd.DataFrame:
    """All trades of one market: time, yes price, contracts, which side the taker bought."""
    http = Http()
    tr = _paged(http, "/markets/trades", "trades", {"ticker": ticker})
    if not tr:
        return pd.DataFrame(columns=["ts", "p", "q", "taker_yes"])

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    return pd.DataFrame({"ts": pd.to_datetime([x.get("created_time") for x in tr], utc=True, format="ISO8601").tz_localize(None),
                         "p": [num(x.get("yes_price_dollars", (x.get("yes_price") or 0) / 100)) for x in tr],
                         "q": [num(x.get("count_fp", x.get("count"))) for x in tr],
                         "taker_yes": [x.get("taker_side") == "yes" for x in tr]})


def update_valuebetennis(out: pathlib.Path) -> dict:
    """Refresh this year's and last year's result files in `out`.  Returns what happened per year."""
    http = Http(delay=3.0)
    done = {}
    this_year = dt.date.today().year
    for y in (this_year - 1, this_year):
        url = f"{VBT}/datasets/valuebetennis-matchs-{y}.csv"
        try:
            r = http.get(url)
        except (Blocked, requests.RequestException) as e:
            done[y] = f"not refreshed ({e})"
            continue
        if r.status_code != 200 or len(r.content) < 500:
            done[y] = f"not refreshed (HTTP {r.status_code})"
            continue
        r.encoding = "utf-8-sig"
        text = r.text
        sep = ";" if text[:2000].count(";") > text[:2000].count(",") else ","
        d = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
        if "match_id" not in d or len(d) < 1000:
            done[y] = "not refreshed (unexpected file)"
            continue
        d.to_csv(out / f"matches_{y}.csv.gz", index=False, compression="gzip")
        done[y] = f"{len(d):,} matches to {d['date'].str[:10].max()}"
    return done
