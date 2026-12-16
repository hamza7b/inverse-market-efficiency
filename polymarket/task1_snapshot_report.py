"""Task 1: one-day descriptive report on a Telonex book_snapshot_25 file.

Usage:
    python3 task1_snapshot_report.py book_snapshot_25_2026-01-20_Yes.parquet

Reports midpoint drift per hour, spread distribution, number of price levels
per side, and how often each side fills all 25 levels (the cap).
Writes a per-hour CSV next to the input file.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_LEVELS = 25


def load(path):
    """Read a snapshot file with numeric columns, sorted by time."""
    df = pd.read_parquet(path)
    price_size_cols = [
        f"{side}_{kind}_{i}"
        for side in ("bid", "ask")
        for kind in ("price", "size")
        for i in range(N_LEVELS)
    ]
    for c in price_size_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.copy()  # defragment after the 100 column conversions
    df["ts"] = pd.to_datetime(df["timestamp_us"].astype("int64"), unit="us", utc=True)
    return df.sort_values("ts").reset_index(drop=True)


def add_book_stats(df):
    """Add levels, best quotes, mid, spread and duration."""
    bid_p = df[[f"bid_price_{i}" for i in range(N_LEVELS)]].to_numpy()
    ask_p = df[[f"ask_price_{i}" for i in range(N_LEVELS)]].to_numpy()
    df["n_bid_levels"] = np.isfinite(bid_p).sum(axis=1)
    df["n_ask_levels"] = np.isfinite(ask_p).sum(axis=1)
    df["best_bid"] = df["bid_price_0"]
    df["best_ask"] = df["ask_price_0"]
    df["mid"] = (df["best_bid"] + df["best_ask"]) / 2
    df["spread"] = df["best_ask"] - df["best_bid"]
    # Time each snapshot stays in force, used for time-weighted shares.
    df["dt_s"] = df["ts"].diff().shift(-1).dt.total_seconds()
    return df


def sanity_checks(df):
    """Counts of ordering and book problems."""
    bid_p = df[[f"bid_price_{i}" for i in range(N_LEVELS)]].to_numpy()
    ask_p = df[[f"ask_price_{i}" for i in range(N_LEVELS)]].to_numpy()
    # Bids should fall with level index, asks should rise.
    bid_ok = np.all(np.nan_to_num(np.diff(bid_p, axis=1), nan=-1) < 0, axis=1)
    ask_ok = np.all(np.nan_to_num(np.diff(ask_p, axis=1), nan=1) > 0, axis=1)
    return {
        "rows": len(df),
        "start": df["ts"].iloc[0],
        "end": df["ts"].iloc[-1],
        "duplicate timestamps": int(df["ts"].duplicated().sum()),
        "rows with bids not strictly decreasing": int((~bid_ok).sum()),
        "rows with asks not strictly increasing": int((~ask_ok).sum()),
        "rows with crossed or locked book (spread <= 0)": int((df["spread"] <= 0).sum()),
        "rows missing best bid or best ask": int(df["mid"].isna().sum()),
        "distinct slugs / outcomes": f"{df['slug'].nunique()} / {df['outcome'].nunique()}",
    }


def hourly(df):
    """Summary per hour."""
    g = df.set_index("ts").groupby(pd.Grouper(freq="1h"))
    out = pd.DataFrame({
        "rows": g.size(),
        "mid_open": g["mid"].first(),
        "mid_close": g["mid"].last(),
        "mid_min": g["mid"].min(),
        "mid_max": g["mid"].max(),
        "spread_median": g["spread"].median(),
        "bid_levels_median": g["n_bid_levels"].median(),
        "ask_levels_median": g["n_ask_levels"].median(),
        "ask_cap_share": g["n_ask_levels"].apply(lambda s: (s == N_LEVELS).mean()),
        "bid_cap_share": g["n_bid_levels"].apply(lambda s: (s == N_LEVELS).mean()),
    })
    out["mid_drift"] = out["mid_close"] - out["mid_open"]
    out["mid_range"] = out["mid_max"] - out["mid_min"]
    return out


def tw_share(mask, w):
    """Time-weighted share of rows matching the mask."""
    w = w.fillna(0)
    return float((mask * w).sum() / w.sum())


def main(path):
    """Print a report on one day of snapshots."""
    path = Path(path)
    df = add_book_stats(load(path))
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)

    print("== Sanity checks ==")
    for k, v in sanity_checks(df).items():
        print(f"  {k}: {v}")

    print("\n== Midpoint over the day ==")
    print(f"  open {df['mid'].iloc[0]:.4f}  close {df['mid'].iloc[-1]:.4f}  "
          f"min {df['mid'].min():.4f}  max {df['mid'].max():.4f}")

    print("\n== Spread distribution (per snapshot, and time-weighted) ==")
    q = df["spread"].quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1])
    print("  quantiles:", ", ".join(f"q{int(k*100)}={v:.4f}" for k, v in q.items()))
    vc = df["spread"].round(4).value_counts(normalize=True).head(8)
    print("  most common spreads (share of snapshots):")
    for s, share in vc.items():
        tws = tw_share(df["spread"].round(4) == s, df["dt_s"])
        print(f"    {s:.4f}: {share:.1%} of rows, {tws:.1%} of time")

    print("\n== Price levels per side ==")
    for side in ("bid", "ask"):
        col = df[f"n_{side}_levels"]
        cap_rows = (col == N_LEVELS).mean()
        cap_time = tw_share(col == N_LEVELS, df["dt_s"])
        print(f"  {side}: min {col.min()}, median {col.median():.0f}, max {col.max()}  |  "
              f"at 25-level cap: {cap_rows:.1%} of rows, {cap_time:.1%} of time")

    # Price reach of the visible book, to see how much of the tail is cut off.
    deepest_ask = df[[f"ask_price_{i}" for i in range(N_LEVELS)]].max(axis=1)
    deepest_bid = df[[f"bid_price_{i}" for i in range(N_LEVELS)]].min(axis=1)
    print(f"  deepest visible ask price: median {deepest_ask.median():.4f}, "
          f"min {deepest_ask.min():.4f}")
    print(f"  deepest visible bid price: median {deepest_bid.median():.4f}, "
          f"max {deepest_bid.max():.4f}")

    print("\n== Per hour (UTC) ==")
    h = hourly(df)
    cols = ["rows", "mid_open", "mid_close", "mid_drift", "mid_range", "spread_median",
            "bid_levels_median", "ask_levels_median", "ask_cap_share", "bid_cap_share"]
    print(h[cols].to_string(float_format=lambda x: f"{x:.4f}"))
    out_csv = path.with_name(path.stem + "_hourly.csv")
    h.to_csv(out_csv)
    print(f"\nWrote {out_csv.name}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "book_snapshot_25_2026-01-20_Yes.parquet")
