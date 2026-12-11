"""Sanity check of the learning traders and market makers (small runs).
Compares with the base lab robots: efficiency, trades, how close trade prices are to
the fair price in each round (learning should bring them closer), and maker activity."""
from dataclasses import replace

import numpy as np
import pandas as pd

from Simulation.sim_market import Config, simulate

K = ["game", "round"]
for cfg in (Config(n_games=60), Config(name="learning_traders", trader="zip", n_games=60),
            Config(name="market_makers", n_makers=2, n_games=60)):
    o, s = simulate(cfg)
    first = s.groupby(K).first()
    tr = o[o["match_time"].notna() & (o["side"] == "Buyer")].merge(first["ce_round"].reset_index(), on=K)
    # the trade price is the price of the offer that was waiting; use the deal list instead
    deals = s.groupby(K)["n_unique_deals_round"].max()
    last_gap = (s.groupby(K)["realized_price"].last() - first["ce_round"]).abs() / first["ce_round"]
    print(f"\n== {cfg.name}")
    print("efficiency median/mean:", round(first["allocative_efficiency_round"].median(), 3),
          round(first["allocative_efficiency_round"].mean(), 3))
    print("trades per round median:", deals.median())
    print("|last trade - fair price| / fair price, median by round:",
          last_gap[deals > 0].groupby(level="round").median().round(3).to_dict())
    print("efficiency mean by round:", first["allocative_efficiency_round"].groupby(level="round").mean().round(3).to_dict())
    mk = o[o["id"] >= 10000]
    if len(mk):
        print("maker offers per round:", round(len(mk) / len(first), 1),
              " maker trades per round:", round(mk["match_time"].notna().sum() / len(first), 2),
              " share of all offers:", round(len(mk) / len(o), 3))
