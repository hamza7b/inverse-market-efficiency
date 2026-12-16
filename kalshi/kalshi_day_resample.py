"""Kalshi intervals when whole days are resampled instead of markets (report Table XVII, last row),
and the share of Yes outcomes by day (Section II-C).

Same 1,328 settled markets as kalshi_minute_eval.py (needs its cache in kalshi/calib/).
Output: kalshi/results/robust/day_resampling.csv, yes_share_by_day.csv
Run:    ./run.sh kalshi/kalshi_day_resample.py
"""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

import kalshi_minute_eval as me

OUT = Path("kalshi/results/robust")
B, SEED = 1000, 0


def boot(d, f, unit, rng):
    """Value of f and its 95% bootstrap interval, resampling whole groups of `unit`."""
    groups = list(d.groupby(unit).indices.values())
    out = [f(d.iloc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])])
           for _ in range(B)]
    return f(d), np.percentile(out, 2.5), np.percentile(out, 97.5)


def main():
    """Repeat three key intervals resampling days instead of markets."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = me.build_panel()[0]
    opened = {m["ticker"]: me.ts(m["open_time"]) for m in me.markets()}
    df["day"] = df.ticker.map(lambda t: dt.datetime.fromtimestamp(opened[t], dt.timezone.utc).date())
    rng = np.random.default_rng(SEED)
    e = df[df.minute.between(1, 14) & df.mid.notna()]
    s = df[df.minute.isin([2, 3, 4, 5]) & df.mid.notna()]
    o = df[df.minute.between(1, 14) & df.mid.notna() & df.option.notna()]
    tests = [("Brier cost of mid + 2.6c, minutes 1-14", e,
              lambda d: np.mean((np.clip(d.mid + .026, 0, 1) - d.y) ** 2 - (d.mid - d.y) ** 2)),
             ("calibration slope, minutes 2-5", s,
              lambda d: me.logit_slope(me.logit(d.mid.to_numpy()), d.y.to_numpy(float))[1]),
             ("Brier option - mid, minutes 1-14", o, lambda d: np.mean((d.option - d.y) ** 2 - (d.mid - d.y) ** 2))]
    rows = []
    for name, d, f in tests:
        for unit in ("ticker", "day"):
            v, lo, hi = boot(d, f, unit, rng)
            rows.append(dict(quantity=name, resample="markets" if unit == "ticker" else "days", value=v, lo=lo, hi=hi))
    res = pd.DataFrame(rows)
    res.round(5).to_csv(OUT / "day_resampling.csv", index=False)
    days = df.groupby("day").agg(markets=("ticker", "nunique"), yes_share=("y", "mean"))
    days.round(3).to_csv(OUT / "yes_share_by_day.csv")
    print(res.round(4).to_string(index=False))
    print(days.round(2).to_string())


if __name__ == "__main__":
    main()
