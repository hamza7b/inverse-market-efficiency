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
import numpy as np

# The feature builder is shared with the simulator; re-exported here for the lab scripts.
from sim_support import BUY_COLS, SELL_COLS, KEYS, build, load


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
