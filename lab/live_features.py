"""Step 1 of the plan: rebuild the Ikica order-book features from waiting offers only.

The paper's features (data_helpers/distribution_features.py, TimeBasedDataSet):
  at each event time t of a round, every trader's latest bid or ask so far,
  and a trader is never removed during the round, even after trading.
  ("running" below)
The waiting-only version ("live" below) is identical except that a trader is
removed from the time of their trade on (match_time <= t). That is what a real
order book shows: a filled order disappears.

Ikica has no cancellations (statuses are Replaced, Expired, Accepted) and each
trader trades at most once per round, so "latest quote minus traders who have
traded" is the exact waiting book. Lin records CANCELLED orders without a cancel
time, so its waiting book cannot be rebuilt exactly, and it is not used here.

build(kind) returns the shipped time_aggregate_dataset rows (same keys, same
targets) with the 22 features recomputed for kind = "running" or "live".
build("running") must reproduce the shipped features; check() tests that.
Output is cached in live_features_cache/.

Run:  PYTHONPATH=inverse_experimental_markets-main ~/venvs/inverse-markets/bin/python live_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from polymarket_converter import BUY_COLS, SELL_COLS, QUANTS

REPO = Path("inverse_experimental_markets-main")
PREP = REPO / "data" / "preprocessed"
CACHE = Path("live_features_cache")
KEYS = ["treatment", "game", "round"]


def _quants(values):
    """Decile features of a list of quotes; zeros if the list is empty, as in the paper."""
    if len(values) == 0:
        return np.zeros(len(QUANTS))  # same fallback as calc_quantile_feats
    return np.quantile(values, QUANTS)


def recompute(orders, tad, kind):
    """22 features for each (treatment, game, round, time) row of tad."""
    # As the repo does: within one second, keep each trader's last record.
    latest = orders.groupby(KEYS + ["time", "id"], sort=False).last().reset_index()
    trade_t = (orders.dropna(subset=["match_time"])
               .groupby(KEYS + ["id"])["match_time"].min())
    feats = np.zeros((len(tad), 22))
    tad_idx = tad.reset_index(drop=True).groupby(KEYS).indices
    for key, g in latest.groupby(KEYS, sort=False):
        if key not in tad_idx:
            continue
        rows = tad_idx[key]
        times = tad["time"].to_numpy()[rows]
        g = g.sort_values("time", kind="stable")
        o_t, o_id = g["time"].to_numpy(), g["id"].to_numpy()
        o_side, o_bid = g["side"].to_numpy(), g["bid"].to_numpy(float)
        traded = trade_t.get(key, pd.Series(dtype=float))
        book = {}  # id -> (side, bid)
        j = 0
        for r, t in sorted(zip(rows, times), key=lambda x: x[1]):
            while j < len(o_t) and o_t[j] <= t:
                book[o_id[j]] = (o_side[j], o_bid[j])
                j += 1
            ids = [i for i in book if kind == "running" or not (traded.get(i, np.inf) <= t)]
            b = [book[i][1] for i in ids if book[i][0] == "Buyer"]
            s = [book[i][1] for i in ids if book[i][0] == "Seller"]
            feats[r] = np.r_[_quants(b), _quants(s)]
    return feats


def load():
    """Load the paper's orders and time-aggregated snapshots."""
    orders = pd.read_feather(PREP / "original_df.ft")
    tad = pd.read_feather(PREP / "time_aggregate_dataset.ft").reset_index(drop=True)
    return orders, tad


def build(kind):
    """Snapshot features of the given kind (running or live), cached on disk."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"ikica_{kind}.ft"
    if f.exists():
        return pd.read_feather(f)
    orders, tad = load()
    out = tad.copy()
    out[BUY_COLS + SELL_COLS] = recompute(orders, tad, kind)
    out.to_feather(f)
    return out


def check():
    """Check that rebuilt features match the shipped ones and report crossed books."""
    _, tad = load()
    run = build("running")
    diff = np.abs(run[BUY_COLS + SELL_COLS].to_numpy() - tad[BUY_COLS + SELL_COLS].to_numpy())
    print(f"rebuilt paper features vs shipped: max abs diff {diff.max():.6g}, "
          f"rows differing {(diff.max(axis=1) > 1e-9).sum()} of {len(tad):,}")
    live = build("live")
    for name, d in (("paper (running)", run), ("waiting only (live)", live)):
        x = d.query("round <= 5 and time <= 120")
        both = (x[BUY_COLS[-1]] > 0) & (x[SELL_COLS[0]] > 0)
        crossed = (x[BUY_COLS[-1]] >= x[SELL_COLS[0]]) & both
        print(f"{name:22s} overlap {100 * crossed[both].mean():.1f}% of rows with both sides, "
              f"rows with an empty side {100 * (~both).mean():.1f}%")


if __name__ == "__main__":
    check()
