"""Reproduce the paired delivery-day bootstrap intervals in report Section II-D."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def cluster_interval(d, days, seed=20261212, B=5000):
    # Same bootstrap implementation and defaults as omie_followup.py.
    """95% bootstrap interval of the median, resampling delivery days."""
    rng = np.random.default_rng(seed)
    days, d = np.asarray(days), np.asarray(d)
    groups = [d[days == k] for k in np.unique(days)]
    if len(groups) < 2:
        raise ValueError("Need at least two delivery days")
    values = [np.median(np.concatenate([
        groups[i] for i in rng.integers(len(groups), size=len(groups))
    ])) for _ in range(B)]
    return np.quantile(values, [0.025, 0.975])


def main():
    """Print paired advantages of the simple estimators with intervals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path(__file__).resolve().parents[1] / "results/followup/checkpoints.csv")
    args = parser.parse_args()
    d = pd.read_csv(args.checkpoints)
    target = "late_30m_spain_involved_vwap"
    models = ["best_mid", "median_mid", "last_trade"]
    z = d.loc[d.checkpoint.eq("rem_30m") & d.future_30m].dropna(subset=[target, "day", *models])
    if len(z) != 100 or z.contract_id.nunique() != 100 or z.day.nunique() != 18:
        raise ValueError("Expected 100 distinct contracts across 18 delivery days")
    e = z[models].sub(z[target], axis=0).abs()
    print(f"Contracts: {len(z)}, delivery days: {z.day.nunique()}")
    print(e.median().to_string())
    for baseline, challenger in [("best_mid", "median_mid"), ("median_mid", "last_trade")]:
        diff = e[baseline] - e[challenger]
        lo, hi = cluster_interval(diff, z.day)
        print(f"{challenger} vs {baseline}: {diff.median():.2f} [{lo:.2f}, {hi:.2f}] EUR/MWh")


if __name__ == "__main__":
    main()
