"""Task 4: convert Telonex book_snapshot_25 files into the paper's 22-feature schema.

Output columns mirror the Ikica time_aggregate_dataset used by lin_eval.py:
    treatment, game, round, time,
    running_buyer_bid_quant_00 .. _10, running_seller_bid_quant_00 .. _10,
    n_unique_deals_round, realized_price
plus helper columns: window_id, window_start, mid, spread, n_bid_traders, n_ask_traders.

How the lab code builds features (data_helpers/distribution_features.py):
    one value per trader id, latest quote kept, everyone who quoted so far in the
    round stays in, then np.quantile at 0, 0.1, ..., 1 per side, per second.

Choices this converter has to make, all exposed as arguments.
They need the professor's view and are NOT settled:

  1. trader       How a "trader" is defined without trader ids (L2 data).
                  "level": one trader per price level (count ignores size).
                  "block": one trader per `block_size` shares at a level
                           (block_size=1 means one trader per share).
  2. memory       "live":    only orders resting in the book at that second.
                  "running": lab-like, every price level seen since the window
                             started stays in with its last known count.
  3. window_s     Length of one pseudo "round" in seconds. Default 120, the cap
                  lin_eval.py applies to the lab data.
  4. max_levels   Use only the best K levels per side. The ask side is always cut
                  at 25 levels in this data, the bid side never has fewer than 10,
                  so K <= 10 keeps both sides equally complete. None = all visible.
  5. price_scale  Prices are multiplied by this. The per-row scaler sets a zero
                  35-65% range to 1, which is about 1% of price in the lab (prices
                  near 100). With price_scale=100 one unit is one cent, which keeps
                  that floor comparable. Only matters for the floor.
  6. round label  All windows get round=1 (assumption 11: use the round-1 setting).

Not available from snapshots: n_unique_deals_round and realized_price need the
`trades` channel. They are filled with 0 and NaN, so only the order-book models
(OB-RLM, GBT) can be applied, and only in their "no deals yet" form.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_LEVELS = 25
QUANTS = np.linspace(0, 1, 11).round(1)
QUANT_SUFFIX = [str(q).replace(".", "") for q in QUANTS]
BUY_COLS = [f"running_buyer_bid_quant_{s}" for s in QUANT_SUFFIX]
SELL_COLS = [f"running_seller_bid_quant_{s}" for s in QUANT_SUFFIX]


def load_snapshots(path):
    """Book snapshots of one file, last row per timestamp."""
    df = pd.read_parquet(path)
    num = {}
    for side in ("bid", "ask"):
        for kind in ("price", "size"):
            cols = [f"{side}_{kind}_{i}" for i in range(N_LEVELS)]
            num[f"{side}_{kind}"] = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    ts = df["timestamp_us"].astype("int64").to_numpy()
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    num = {k: v[order] for k, v in num.items()}
    # Several rows share one exchange timestamp: sub-steps of one event,
    # including the crossed books seen in task 1. Keep the last one.
    last = np.r_[ts[1:] != ts[:-1], True]
    return ts[last], {k: v[last] for k, v in num.items()}, df["slug"].iloc[0]


def per_second_index(ts_us):
    """For every whole second of the day, the index of the last snapshot at or before it."""
    sec = ts_us // 1_000_000
    grid = np.arange(sec[0], sec[-1] + 1)
    idx = np.searchsorted(sec, grid, side="right") - 1
    return grid, idx


def side_levels(prices, sizes, max_levels):
    """Valid price levels of one side."""
    ok = np.isfinite(prices) & np.isfinite(sizes) & (sizes > 0)
    p, s = prices[ok], sizes[ok]
    if max_levels is not None:
        p, s = p[:max_levels], s[:max_levels]  # level 0 is the best price
    return p, s


def counts(sizes, trader, block_size):
    """Traders represented by each level."""
    if trader == "level":
        return np.ones(len(sizes), dtype=int)
    if trader == "block":
        return np.maximum(1, np.round(sizes / block_size)).astype(int)
    raise ValueError(trader)


def quantiles(values_by_price):
    """values_by_price: dict price -> number of traders at that price."""
    if not values_by_price:
        return np.zeros(len(QUANTS))  # same fallback as calc_quantile_feats
    prices = np.fromiter(values_by_price.keys(), float)
    n = np.fromiter(values_by_price.values(), int)
    return np.quantile(np.repeat(prices, n), QUANTS)


def convert(path, trader="level", block_size=100.0, memory="live", window_s=120,
            max_levels=None, price_scale=100.0):
    """Turn book snapshots into per-second feature rows."""
    ts, book, slug = load_snapshots(path)
    grid, idx = per_second_index(ts)
    day = pd.to_datetime(grid[0], unit="s", utc=True).strftime("%Y-%m-%d")

    rows = []
    buy_mem, sell_mem = {}, {}
    for k, (sec, i) in enumerate(zip(grid, idx)):
        w, t = divmod(k, window_s)
        if t == 0:
            buy_mem, sell_mem = {}, {}
        bp, bs = side_levels(book["bid_price"][i], book["bid_size"][i], max_levels)
        ap, as_ = side_levels(book["ask_price"][i], book["ask_size"][i], max_levels)
        buy_now = dict(zip(bp * price_scale, counts(bs, trader, block_size)))
        sell_now = dict(zip(ap * price_scale, counts(as_, trader, block_size)))
        if memory == "running":
            buy_mem.update(buy_now)
            sell_mem.update(sell_now)
            buy, sell = buy_mem, sell_mem
        elif memory == "live":
            buy, sell = buy_now, sell_now
        else:
            raise ValueError(memory)
        best_bid = book["bid_price"][i][0] * price_scale
        best_ask = book["ask_price"][i][0] * price_scale
        rows.append((slug, day, 1, t, w, sec - t, *quantiles(buy), *quantiles(sell),
                     (best_bid + best_ask) / 2, best_ask - best_bid,
                     sum(buy.values()), sum(sell.values())))

    out = pd.DataFrame(rows, columns=["treatment", "game", "round", "time", "window_id",
                                      "window_start", *BUY_COLS, *SELL_COLS, "mid", "spread",
                                      "n_bid_traders", "n_ask_traders"])
    out["window_start"] = pd.to_datetime(out["window_start"], unit="s", utc=True)
    out["n_unique_deals_round"] = 0
    out["realized_price"] = np.nan
    # Drop the last window if it is shorter than window_s.
    full = out.groupby("window_id")["time"].transform("size") == window_s
    return out[full].reset_index(drop=True)


def main():
    """Command-line entry point of the converter."""
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--trader", default="level", choices=["level", "block"])
    ap.add_argument("--block-size", type=float, default=100.0)
    ap.add_argument("--memory", default="live", choices=["live", "running"])
    ap.add_argument("--window-s", type=int, default=120)
    ap.add_argument("--max-levels", type=int, default=None)
    ap.add_argument("--price-scale", type=float, default=100.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = convert(a.path, a.trader, a.block_size, a.memory, a.window_s, a.max_levels, a.price_scale)
    tag = f"{a.trader}{'' if a.trader == 'level' else int(a.block_size)}_{a.memory}_w{a.window_s}" \
          f"_k{a.max_levels or 'all'}"
    out = Path(a.out) if a.out else Path(a.path).with_name(Path(a.path).stem + f"_feats_{tag}.parquet")
    df.to_parquet(out)
    print(f"{len(df):,} rows, {df['window_id'].nunique()} windows -> {out.name}")


if __name__ == "__main__":
    main()
