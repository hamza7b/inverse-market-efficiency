"""Could the gaps be traded? Spread, cost and model deviations by minute (report Table XVI).

Cost of buying Yes at the ask and holding to settlement = half the spread + taker fee,
fee = M * FEE * p * (1 - p) dollars per contract, before the per-order rounding up to the
next cent (rounding is left out, so the cost of a single contract is slightly understated).
FEE = 0.07 is the coefficient of Kalshi's fee schedule; M = 1 for KXBTC15M (Kalshi's public API
reports a quadratic fee with multiplier 1 for this series).
Also: profit per contract, after fees, of always buying Yes at the ask when the lab model
is above it, with a 95% interval from 1,000 resamples of whole markets.

Inputs: kalshi/results/models_eval/panel_minutes.csv (kalshi_models_eval.py fit),
        kalshi/results/minute_eval/shift_cost_by_minute.csv (kalshi_shift_cost.py).
Output: kalshi/results/models_eval/costs_by_minute.csv, costs_trading.csv
Run:    ./run.sh kalshi/kalshi_costs.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEE = 0.07
OUT = Path("kalshi/results/models_eval")


def main():
    """Compare model gaps with trading cost by minute, and score buying at the ask after fees."""
    d = pd.read_csv(OUT / "panel_minutes.csv")
    d = d[d.mid.notna()].copy()
    d["cost_c"] = (d.spread / 2 + FEE * d.mid * (1 - d.mid)) * 100
    for n in ("lab_paper", "lab_live"):
        d[f"gap_{n}_c"] = (d[n] - d.mid).abs() * 100
    g = d.groupby("minute").agg(spread_c=("spread", "median"), cost_c=("cost_c", "median"),
                                gap_lab_paper_c=("gap_lab_paper_c", "median"),
                                gap_lab_live_c=("gap_lab_live_c", "median"))
    g["spread_c"] *= 100
    bias = pd.read_csv("kalshi/results/minute_eval/shift_cost_by_minute.csv").set_index("minute")
    g["outcome_minus_mid_c"] = -bias.bias_mid_minus_y * 100        # 1,328 settled markets
    g.round(3).to_csv(OUT / "costs_by_minute.csv")

    rows, rng = [], np.random.default_rng(0)
    for n in ("lab_paper", "lab_live"):
        buy = d[n] > d.ask + 1e-9
        net = ((d.y - d.ask) * 100 - FEE * 100 * d.ask * (1 - d.ask))[buy]
        t = d[buy].assign(v=net).groupby("ticker").v.agg(["sum", "count"])
        r = rng.integers(0, len(t), (1000, len(t)))
        boot = t["sum"].to_numpy()[r].sum(1) / t["count"].to_numpy()[r].sum(1)
        rows.append(dict(model=n, trades=int(buy.sum()), markets=len(t), net_per_contract_c=net.mean(),
                         lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
    pd.DataFrame(rows).round(3).to_csv(OUT / "costs_trading.csv", index=False)
    print(g.round(2).to_string())
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
