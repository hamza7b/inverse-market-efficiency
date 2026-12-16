"""
Common-value dial variant of sim/sim_market.py (kept separate so sim/sim_market.py
stays unchanged for shading/integrity).

Only what the dial changes is defined here: the values (v = V + (1 - w)(v_lab - V)),
unrounded quotes, the answer key when there are no gains from trade, and the simulate
loop that uses them. The order book, the other traders and matching are inherited.
"""
import functools
from dataclasses import dataclass

import numpy as np
import pandas as pd

import sim_market as base
from data_helpers import comp_equilibrium
from data_helpers.comp_equilibrium import get_equilibrium
from sim_market import new_memory, offer_times

lab_inputs = functools.lru_cache(maxsize=1)(base.lab_inputs)


@dataclass(frozen=True)
class Config(base.Config):
    """Settings of one simulated scenario; common_weight is the common-value dial w."""

    common_weight: float | None = None   # w in [0, 1): v_i(w) = V + (1 - w) * (v_i^lab - V)


def game_values(rng, values, cfg):
    """Buyer values and seller costs for one game, changed according to the scenario."""
    if cfg.common_weight is None:
        return base.game_values(rng, values, cfg)
    buyers, sellers, ce = values
    weight = float(cfg.common_weight)
    buyers = ce + (1.0 - weight) * (buyers - ce)
    sellers = ce + (1.0 - weight) * (sellers - ce)
    if cfg.crowd > 1:
        buyers = np.repeat(buyers, cfg.crowd) + rng.normal(0, 2 * (1.0 - weight), len(buyers) * cfg.crowd)
        sellers = np.repeat(sellers, cfg.crowd) + rng.normal(0, 2 * (1.0 - weight), len(sellers) * cfg.crowd)
    return np.maximum(1e-3, np.asarray(buyers, dtype=float)), np.maximum(1e-3, np.asarray(sellers, dtype=float))


class Round(base.Round):
    """One round whose real traders quote unrounded prices when the dial is on."""

    def real_offer(self, t, i):
        """Post one offer of a real trader, never at a loss against its value or cost."""
        if self.cfg.common_weight is None:
            return super().real_offer(t, i)
        if self.cfg.trader == "zip":
            raise NotImplementedError("learning traders are not supported with the common-value dial")
        v = self.value[i]
        if self.real_side[i] == "Buyer":
            price = min(max(1e-3, v * float(self.rng.choice(self.bid_ratio))), v)
        else:
            price = float(max(v * float(self.rng.choice(self.ask_ratio)), v))
        self.post(t, i, i, self.real_side[i], price, float(v))


def answer_key(r, posted_ids):
    """Fair price and efficiency from the real traders' values (paper's code)."""
    full_df = pd.DataFrame({"id": np.arange(len(r.value)), "side": r.real_side, "valuation": r.value})
    vals = full_df[full_df["id"].isin(posted_ids)]          # the lab counts traders who appear
    if not ((vals["side"] == "Buyer").any() and (vals["side"] == "Seller").any()):
        vals = full_df
    max_buyer = float(vals.loc[vals["side"] == "Buyer", "valuation"].max())
    min_seller = float(vals.loc[vals["side"] == "Seller", "valuation"].min())
    if max_buyer < min_seller:
        ce_mid, got = 0.5 * (max_buyer + min_seller), 0.0
    else:
        (lo, hi), got, _ = get_equilibrium(vals)
        ce_mid = (lo + hi) / 2
    realised = r.value[r.final_buyers].sum() - r.value[r.sold_sellers].sum()
    return ce_mid, got, (realised / got if got > 0 else 0.0)


def simulate(cfg=Config()):
    """Simulate all games and rounds of a scenario.

    Returns (orders, snapshots) in the column layout of the lab data, with the true
    equilibrium price and efficiency of each round in the snapshots.
    """
    rng = np.random.default_rng(cfg.seed)
    sets, bid_ratio, ask_ratio = lab_inputs()
    all_orders, all_snaps = [], []
    for game in range(cfg.n_games):
        buyers, sellers = game_values(rng, sets[rng.integers(len(sets))], cfg)
        mem = new_memory(rng, len(buyers), np.r_[buyers, sellers], bid_ratio, ask_ratio) \
            if cfg.trader == "zip" else None
        for rnd in range(1, cfg.n_rounds + 1):
            r = Round(rng, buyers, sellers, cfg, bid_ratio, ask_ratio, mem).run()
            if not r.rows:
                continue
            o = pd.DataFrame(r.rows)
            o["treatment"], o["game"], o["round"] = cfg.name, game, rnd
            ce, got, ae = answer_key(r, o.loc[o["id"] < 10000, "id"].unique())
            deal_t = np.array([d[0] for d in r.deals]); deal_p = np.array([d[1] for d in r.deals])
            snap = pd.DataFrame({"time": np.sort(o["time"].unique())})
            idx = np.searchsorted(deal_t, snap["time"].to_numpy(), side="right")
            snap["n_unique_deals_round"] = idx
            snap["realized_price"] = np.where(idx > 0, deal_p[np.maximum(idx - 1, 0)] if len(deal_p) else 0, 0.0)
            snap["treatment"], snap["game"], snap["round"] = cfg.name, game, rnd
            snap["ce_round"], snap["GOT_round"], snap["allocative_efficiency_round"] = ce, got, ae
            all_orders.append(o)
            all_snaps.append(snap)
    orders = pd.concat(all_orders, ignore_index=True)
    snaps = pd.concat(all_snaps, ignore_index=True).query("time <= 120").reset_index(drop=True)
    cols = ["treatment", "game", "round", "time", "id", "side", "valuation", "bid", "match_time"]
    return orders[cols], snaps
