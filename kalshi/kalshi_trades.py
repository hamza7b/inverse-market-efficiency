"""Download all public trades for the Kalshi markets recorded by kalshi_recorder.py.

Reads the market list in <books>/<series>/markets.jsonl and saves one parquet
file per market in <out>/<series>/<ticker>.parquet with columns:
  ts (UTC), yes_price, no_price, size, taker_side ("yes"/"no"),
  taker_book_side ("bid"/"ask"), trade_id, is_block_trade
Markets settled before Kalshi's historical cutoff are read from /historical/trades.
Markets already downloaded are skipped. Free public API, no account.

Run:
  python3 kalshi_trades.py                 # all markets in kalshi_books/KXBTC15M
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "research-client", "Accept": "application/json"}


def get(path, tries=8):
    """GET a JSON reply from the Kalshi API, retrying on rate limits and network errors."""
    for k in range(tries):
        try:
            req = urllib.request.Request(API + path, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            time.sleep(2 ** k)
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def trades_for(ticker, historical):
    """All trades of one market, following the pagination cursor."""
    base = "/historical/trades" if historical else "/markets/trades"
    rows, cursor = [], ""
    while True:
        d = get(f"{base}?ticker={ticker}&limit=1000" + (f"&cursor={cursor}" if cursor else ""))
        rows += d["trades"]
        cursor = d.get("cursor") or ""
        if not cursor or not d["trades"]:
            return rows
        time.sleep(0.1)  # stay gentle with the public rate limit


def to_frame(rows):
    """Convert raw trades to a time-sorted table."""
    df = pd.DataFrame({
        "ts": pd.to_datetime([r["created_time"] for r in rows], utc=True, format="ISO8601"),
        "yes_price": [float(r["yes_price_dollars"]) for r in rows],
        "no_price": [float(r["no_price_dollars"]) for r in rows],
        "size": [float(r["count_fp"]) for r in rows],
        "taker_side": [r.get("taker_outcome_side") or r.get("taker_side") for r in rows],
        "taker_book_side": [r.get("taker_book_side") for r in rows],
        "trade_id": [r["trade_id"] for r in rows],
        "is_block_trade": [bool(r.get("is_block_trade")) for r in rows],
    })
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def main():
    """Download the trades of every recorded market; existing files are skipped."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="KXBTC15M")
    ap.add_argument("--books", default="kalshi_books")
    ap.add_argument("--out", default="kalshi_trades")
    ap.add_argument("--workers", type=int, default=6, help="markets downloaded in parallel")
    a = ap.parse_args()

    tickers = list(dict.fromkeys(
        json.loads(line)["ticker"] for line in open(Path(a.books) / a.series / "markets.jsonl")))
    out = Path(a.out) / a.series
    out.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(get("/historical/cutoff")["trades_created_ts"])

    cutoff_ts = cutoff

    def one(t):
        """Download one finished market's trades and return a status line."""
        f = out / f"{t}.parquet"
        if f.exists():
            return f"{t}: already downloaded"
        m = get(f"/markets/{t}")["market"]
        if m.get("status") not in ("finalized", "settled", "determined", "closed"):
            return f"{t}: not finished yet ({m.get('status')}), skipped"
        historical = pd.Timestamp(m["close_time"]) < cutoff_ts
        df = to_frame(trades_for(t, historical))
        tmp = f.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.replace(f)  # a half-written file never looks finished
        return (f"{t}: {len(df):,} trades, {df['ts'].min():%H:%M:%S} to {df['ts'].max():%H:%M:%S}, "
                f"result {m.get('result')}")

    def safe(t):
        """Run one() and report a failure instead of stopping the other downloads."""
        try:
            return one(t)
        except Exception as e:
            return f"{t}: FAILED {e!r}"

    # Several markets at a time: each has tens of thousands of trades.
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for msg in ex.map(safe, tickers):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
