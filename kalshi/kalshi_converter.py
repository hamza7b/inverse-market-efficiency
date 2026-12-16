"""Convert recorded Kalshi books + trades into the paper's 22-feature schema.

Same output columns as polymarket_converter.py (which mirrors the Ikica
time_aggregate_dataset used by lin_eval.py), so the same model code can be used.

Inputs (from kalshi_recorder.py and kalshi_trades.py):
  kalshi_books/<series>/<ticker>.jsonl.gz      one book photo per second
  kalshi_books/<series>/markets.jsonl          open/close time, strike
  kalshi_trades/<series>/<ticker>.parquet      every trade

One Kalshi market = one round:
  treatment = series, game = date, round = 1, window_id = market number,
  time = seconds since the market opened (0 .. 899).
For each second, the book is the last photo taken at or before that second.
Seconds before the first photo of a market are dropped.

Choices, all exposed as arguments and NOT settled:
  trader       "level": one trader per price level. "block": one per block_size contracts.
  max_levels   use only the best K levels per side (None = all). Kalshi shows the
               full book (about 140 levels per side), with long tails at 0.1 cent steps
               near 0 and 1. With "level" those tails weigh as much as the best prices.
  price_scale  prices times this (100 = cents, as for Polymarket).
Deals:
  n_unique_deals_round = number of trades since the market opened (raw count,
  NOT capped at 5 like the lab code does). realized_price = last trade's Yes price.
  Kalshi has about 40-55 trades per second, so the lab's 0-5 deal range is passed
  in the first second. This is a known mismatch, see the step-2 notes.
Extra columns: mid, spread, n_bid_traders, n_ask_traders, result (1 = Yes, 0 = No,
NaN if unknown), floor_strike, ticker.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kalshi_load import read_polls, yes_book
from polymarket_converter import BUY_COLS, SELL_COLS, counts, quantiles

MAX_STALE_MS = 5000  # a second is dropped if the latest photo is older than this


def load_results(tickers):
    """Market results from Kalshi's public API (free). Missing ones stay NaN."""
    import urllib.request
    out = {}
    for t in tickers:
        try:
            req = urllib.request.Request(
                f"https://api.elections.kalshi.com/trade-api/v2/markets/{t}",
                headers={"User-Agent": "research-client"})
            r = json.load(urllib.request.urlopen(req, timeout=20))["market"].get("result")
            out[t] = {"yes": 1.0, "no": 0.0}.get(r, np.nan)
        except Exception:
            out[t] = np.nan
    return out


def convert_market(meta, books_dir, trades_dir, trader, block_size, max_levels, price_scale):
    """Turn one market's recorded books and trades into one feature row per second."""
    t = meta["ticker"]
    polls = read_polls(books_dir / f"{t}.jsonl.gz")
    if not polls:
        return None
    open_ms = int(pd.Timestamp(meta["open_time"]).timestamp() * 1000)
    close_ms = int(pd.Timestamp(meta["close_time"]).timestamp() * 1000)
    poll_t = np.array([p["t"] for p in polls])

    tf = trades_dir / f"{t}.parquet"
    if tf.exists():
        tr = pd.read_parquet(tf)
        epoch = pd.Timestamp("1970-01-01", tz="UTC")
        tr_ms = ((tr["ts"] - epoch) // pd.Timedelta(milliseconds=1)).to_numpy()
        tr_px = tr["yes_price"].to_numpy() * price_scale
    else:
        tr_ms, tr_px = np.array([], dtype=np.int64), np.array([])

    rows = []
    n_sec = (close_ms - open_ms) // 1000
    for s in range(n_sec):
        sec_end = open_ms + (s + 1) * 1000          # state at the end of second s
        i = np.searchsorted(poll_t, sec_end, side="right") - 1
        if i < 0 or poll_t[i] < open_ms:
            continue                                # no photo yet in this market
        if sec_end - poll_t[i] > MAX_STALE_MS:
            continue                                # recording gap or stopped: no fresh photo
        bp, bs, ap, as_ = yes_book(polls[i])
        if max_levels is not None:
            bp, bs, ap, as_ = bp[:max_levels], bs[:max_levels], ap[:max_levels], as_[:max_levels]
        buy = dict(zip(bp * price_scale, counts(bs, trader, block_size)))
        sell = dict(zip(ap * price_scale, counts(as_, trader, block_size)))
        k = np.searchsorted(tr_ms, sec_end, side="left")   # trades before the end of second s
        best_bid = bp[0] * price_scale if len(bp) else np.nan
        best_ask = ap[0] * price_scale if len(ap) else np.nan
        rows.append((s, *quantiles(buy), *quantiles(sell),
                     (best_bid + best_ask) / 2, best_ask - best_bid,
                     sum(buy.values()), sum(sell.values()),
                     int(k), tr_px[k - 1] if k > 0 else np.nan))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["time", *BUY_COLS, *SELL_COLS, "mid", "spread",
                                     "n_bid_traders", "n_ask_traders",
                                     "n_unique_deals_round", "realized_price"])
    # Near the end of a market one side can be empty (price at 0.999 or 0.001).
    # quantiles() then returns zeros, as the lab code does. Flag these seconds.
    df["one_side_empty"] = (df["n_bid_traders"] == 0) | (df["n_ask_traders"] == 0)
    df.insert(0, "ticker", t)
    df["window_start"] = pd.Timestamp(meta["open_time"])
    df["floor_strike"] = meta.get("floor_strike")
    return df


def convert(series="KXBTC15M", books="kalshi_books", trades="kalshi_trades", trader="level",
            block_size=100.0, max_levels=None, price_scale=100.0, min_coverage=0.95):
    """Convert every market of a series, dropping those recorded less than min_coverage."""
    books_dir, trades_dir = Path(books) / series, Path(trades) / series
    metas = {}
    for line in open(books_dir / "markets.jsonl"):
        m = json.loads(line)
        metas[m["ticker"]] = m
    results = load_results(list(metas))
    frames = []
    for w, (t, meta) in enumerate(metas.items()):
        df = convert_market(meta, books_dir, trades_dir, trader, block_size, max_levels, price_scale)
        if df is None:
            continue
        n_sec = (pd.Timestamp(meta["close_time"]) - pd.Timestamp(meta["open_time"])).total_seconds()
        cov = len(df) / n_sec
        if cov < min_coverage:
            print(f"  {t}: only {cov:.0%} of the market recorded, dropped")
            continue
        df["window_id"] = w
        df["result"] = results.get(t, np.nan)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "treatment", series)
    out.insert(1, "game", out["window_start"].dt.strftime("%Y-%m-%d"))
    out.insert(2, "round", 1)
    return out


def main():
    """Command-line entry point: convert the recordings and write a parquet file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="KXBTC15M")
    ap.add_argument("--trader", default="level", choices=["level", "block"])
    ap.add_argument("--block-size", type=float, default=100.0)
    ap.add_argument("--max-levels", type=int, default=None)
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--out-dir", default="kalshi_features")
    a = ap.parse_args()
    df = convert(a.series, trader=a.trader, block_size=a.block_size,
                 max_levels=a.max_levels, min_coverage=a.min_coverage)
    tag = f"{a.trader}{'' if a.trader == 'level' else int(a.block_size)}_live_k{a.max_levels or 'all'}"
    Path(a.out_dir).mkdir(exist_ok=True)
    f = Path(a.out_dir) / f"{a.series}_{tag}.parquet"
    df.to_parquet(f)
    print(f"{len(df):,} rows, {df['window_id'].nunique()} markets -> {f}")


if __name__ == "__main__":
    main()
