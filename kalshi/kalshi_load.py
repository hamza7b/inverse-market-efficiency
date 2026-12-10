"""Load books saved by kalshi_recorder.py and turn them into Yes bids and Yes asks.

Kalshi lists buy offers only:
  yes = people offering to buy Yes at price p
  no  = people offering to buy No at price q, which is the same as
        offering to sell Yes at 1 - q.
So Yes asks are (1 - q, size) for every No bid q.

Usage:
  python3 kalshi_load.py kalshi_books/KXBTC15M/<ticker>.jsonl.gz
"""
import gzip
import json
import sys

import numpy as np
import pandas as pd


def read_polls(path):
    """Read <ticker>.jsonl.gz and/or <ticker>.jsonl (the file of a market whose
    recording was cut off before it could be compressed). Either name works."""
    path = str(path)
    base = path[:-3] if path.endswith(".gz") else path
    rows = []
    for p, opener in ((base + ".gz", gzip.open), (base, open)):
        try:
            with opener(p, "rt") as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # half-written last line after a crash
        except FileNotFoundError:
            pass
        except (EOFError, gzip.BadGzipFile):
            pass  # a gzip cut off by a crash: keep the lines read so far
    rows.sort(key=lambda r: r["t"])
    return rows


def yes_book(poll):
    """Return (bid_prices, bid_sizes, ask_prices, ask_sizes), best price first."""
    yes = sorted(poll["yes"], key=lambda x: -x[0])
    asks = sorted(((round(1 - q, 4), s) for q, s in poll["no"]), key=lambda x: x[0])
    bp = np.array([p for p, _ in yes]); bs = np.array([s for _, s in yes])
    ap = np.array([p for p, _ in asks]); as_ = np.array([s for _, s in asks])
    return bp, bs, ap, as_


def summary_frame(path):
    """One row per poll: time, best bid, best ask, mid, spread, levels per side."""
    out = []
    for poll in read_polls(path):
        bp, _, ap, _ = yes_book(poll)
        bb = bp[0] if len(bp) else np.nan
        ba = ap[0] if len(ap) else np.nan
        out.append((poll["t"], poll["lat_ms"], bb, ba, len(bp), len(ap)))
    df = pd.DataFrame(out, columns=["t_ms", "lat_ms", "best_bid", "best_ask", "n_bid", "n_ask"])
    df["ts"] = pd.to_datetime(df["t_ms"], unit="ms", utc=True)
    df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
    df["spread"] = df["best_ask"] - df["best_bid"]
    return df


if __name__ == "__main__":
    df = summary_frame(sys.argv[1])
    gaps = df["t_ms"].diff().dropna() / 1000
    print(f"polls {len(df)}, from {df['ts'].iloc[0]} to {df['ts'].iloc[-1]}")
    print(f"gap between polls: median {gaps.median():.2f} s, max {gaps.max():.2f} s")
    print(f"request time: median {df['lat_ms'].median():.0f} ms")
    print(f"crossed or locked books (spread <= 0): {(df['spread'] <= 0).sum()}")
    print(f"levels per side: bids median {df['n_bid'].median():.0f}, asks median {df['n_ask'].median():.0f}")
    print(df[["ts", "best_bid", "best_ask", "mid", "spread"]].iloc[::max(1, len(df) // 8)].to_string(index=False))
