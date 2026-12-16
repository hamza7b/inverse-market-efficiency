"""Do the Kalshi results on the settled markets survive other choices?

Varies: handling of midpoints near 0 and 1, first against second half of the sample, and the
volatility window of the option value. Also the calibration slope pooled over minutes 2 to 5
with markets as clusters. 95% intervals = 1000 bootstrap draws of whole markets.
Needs the cache of kalshi_minute_eval.py. Output: kalshi/results/robust/
"""
from pathlib import Path

import numpy as np
import pandas as pd

import kalshi_minute_eval as me

OUT = Path("kalshi/results/robust")
B, SEED = 1000, 0
GROUPS = {"2-5": [2, 3, 4, 5], "6-13": list(range(6, 14)), "14": [14]}
# name: (logit clip, drop midpoints at or beyond this distance from 0 and 1)
PENNY = {"clip at 1c (current)": (0.01, None), "clip at 0.1c": (0.001, None),
         "drop mid <= 1c or >= 99c": (0.01, 0.01), "drop mid <= 2c or >= 98c": (0.01, 0.02)}
WINDOWS = [15, 30, 60, 120, 240]


def draws(tickers):
    """Row indices of each bootstrap sample of markets."""
    rows = list(pd.Series(np.arange(len(tickers))).groupby(np.asarray(tickers)).indices.values())
    rng = np.random.default_rng(SEED)
    for d in rng.integers(0, len(rows), (B, len(rows))):
        yield np.concatenate([rows[i] for i in d])


def slope(df, eps, drop):
    """Calibration slope with a market bootstrap, for one clipping or filtering choice."""
    d = df[df.mid.notna()]
    if drop is not None:
        d = d[(d.mid > drop + 1e-9) & (d.mid < 1 - drop - 1e-9)]
    x, y = me.logit(d.mid.to_numpy(), eps), d.y.to_numpy(float)
    b = me.logit_slope(x, y)[1]
    boot = [me.logit_slope(x[i], y[i])[1] for i in draws(d.ticker)]
    return dict(rows=len(d), markets=d.ticker.nunique(), slope=b, lo=me.ci(boot)[0], hi=me.ci(boot)[1])


def mean_diff(d, value):
    """Mean of value with a 95% interval from resampling markets."""
    boot = [value[i].mean() for i in draws(d.ticker)]
    return value.mean(), *me.ci(boot)


def main():
    """Redo the slope, option and constant-shift results under other analysis choices."""
    OUT.mkdir(parents=True, exist_ok=True)
    panels = {}
    for w in WINDOWS:
        me.VOL_WINDOW = w
        panels[w] = me.build_panel()[0]
    df = panels[60]
    opened = {m["ticker"]: me.ts(m["open_time"]) for m in me.markets()}
    order = sorted(df.ticker.unique(), key=opened.get)
    first = set(order[: len(order) // 2])
    samples = {"all": df, "first half": df[df.ticker.isin(first)], "second half": df[~df.ticker.isin(first)]}

    slopes = []
    for g, mins in GROUPS.items():
        for name, (eps, drop) in PENNY.items():
            slopes.append(dict(minutes=g, sample="all", treatment=name,
                               **slope(df[df.minute.isin(mins)], eps, drop)))
        for s in ("first half", "second half"):
            d = samples[s]
            slopes.append(dict(minutes=g, sample=s, treatment="clip at 1c (current)",
                               **slope(d[d.minute.isin(mins)], 0.01, None)))
    slopes = pd.DataFrame(slopes)

    # option value minus mid, and mid minus outcome, minutes 1-14 (one row per market and minute)
    gaps = []
    for s, ids in (("all", set(order)), ("first half", first), ("second half", set(order) - first)):
        for w in WINDOWS:
            d = panels[w]
            d = d[d.ticker.isin(ids) & d.minute.between(1, 14) & d.mid.notna() & d.option.notna()]
            v = ((d.option - d.y) ** 2 - (d.mid - d.y) ** 2).to_numpy()
            m, lo, hi = mean_diff(d, v)
            gaps.append(dict(quantity="Brier option - mid", sample=s, vol_window=w, rows=len(d), value=m, lo=lo, hi=hi))
        d = samples[s]
        for g, mins in (("1-7", range(1, 8)), ("8-14", range(8, 15))):
            e = d[d.minute.isin(mins) & d.mid.notna()]
            m, lo, hi = mean_diff(e, ((e.y - e.mid) * 100).to_numpy())
            gaps.append(dict(quantity=f"outcome - mid, cents, minutes {g}", sample=s, rows=len(e), value=m, lo=lo, hi=hi))
    # Brier cost of adding the lab model's constant to the mid, minutes 1-14
    for s in samples:
        e = samples[s]
        e = e[e.minute.between(1, 14) & e.mid.notna()]
        for c in (0.0129, 0.026):
            v = ((np.clip(e.mid + c, 0, 1) - e.y) ** 2 - (e.mid - e.y) ** 2).to_numpy()
            m, lo, hi = mean_diff(e, v)
            gaps.append(dict(quantity=f"Brier cost of mid + {c * 100:.2f}c", sample=s, rows=len(e),
                             value=m, lo=lo, hi=hi))
    gaps = pd.DataFrame(gaps)

    slopes.to_csv(OUT / "calibration_slope.csv", index=False)
    gaps.to_csv(OUT / "option_and_bias.csv", index=False)
    print(slopes.round(3).to_string(index=False))
    print(gaps.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
