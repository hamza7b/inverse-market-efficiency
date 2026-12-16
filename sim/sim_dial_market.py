"""Simulated continuous double auction with robot traders whose values we know.

Common-value dial variant of sim/sim_market.py (kept separate so sim/sim_market.py
stays byte-identical for shading/integrity).

Base scenario ("lab") copies the lab rules (Ikica):
  * each market ("game") takes the buyer values and seller costs of a real Ikica
    game, so fair prices look like the lab's. The same values hold for all rounds.
  * each round lasts 120 s. Each trader trades at most one unit per round.
  * robots are "zero-intelligence with a budget" (Gode and Sunder 1993): a buyer
    never bids above its value, a seller never asks below its cost. How far below or
    above is drawn at random from the ratios seen in the lab (bid/value, ask/cost).
    Robots do not look at the book and do not learn.
  * offers arrive at random, front-loaded like the lab (37 % in the first 30 s).
    A robot's new offer replaces its old one.
  * matching follows the lab's "First" price rule: a new bid at or above the best ask
    trades at the best ask's price, and the other way round. Both traders then leave.

Rule breakers (Config fields, all off in the base scenario), one lab rule each:
  orders_per_round  fewer offers, so some good trades never happen (lower efficiency)
  shock_sd          stable values: at 60 s every value moves by the same random amount
                    (news). Robots' standing offers are not updated.
  n_speculators     no resale: robots with no value of their own buy low and try to
                    resell higher. A unit left with a speculator at the end is wasted.
  crowd             few traders: every trader is copied `crowd` times (with small
                    value noise) and offers scale the same way.
  common_sd         private values: all values are drawn close to one shared value
                    (the game's fair price), as in a betting market.

Smarter robots (Config fields, off in the base scenario):
  trader="zip"      learning traders, a simplified ZIP (Cliff 1997). Each real trader
                    keeps a profit margin (buyer price = value * (1 - margin), seller
                    price = cost * (1 + margin)). Each time it is its turn to post, it
                    moves its price part of the way towards a target set by the market:
                      - after a trade at price q: a buyer whose price was at or above q
                        aims a little below q (it could have paid less), a buyer below
                        q aims a little above q (it would have missed the deal);
                        sellers mirror this.
                      - before any trade: a buyer at or below the best bid aims a
                        little above it; a seller at or above the best ask aims a
                        little below it.
                    Update: delta = beta * (target - price), with momentum gamma
                    (Widrow-Hoff, as in ZIP). The price never crosses the trader's own
                    value. Margins carry over from one round to the next within a game,
                    so robots learn across rounds like the students did.
                    Simplification vs ZIP: a robot updates only when it posts.
  n_makers          market makers: robots with no value of their own that keep a bid
                    and an ask around the current price and earn the gap (as on
                    Kalshi). Reference price = book midpoint, else last trade, else the
                    median value. Half-spread 2-6 % of it. Quotes lean down when the
                    maker holds units. A maker can only sell units it bought (no short
                    selling) and holds at most 2. From 100 s it sells at the best bid.
                    A unit left with a maker at the end is wasted, like a speculator's.

Answer key, with the paper's own code (data_helpers.comp_equilibrium) on the real
traders' values (speculators and makers have none):
  ce_round = midpoint of the equilibrium price range (after the shock, if any)
  allocative_efficiency_round = (values of real buyers who end up with a unit
      - costs of real sellers who sold) / best possible gains.

Output has the columns used by live_features.py and lin_eval.py:
  orders: treatment, game, round, time, id, side, valuation, bid, match_time
  snaps:  treatment, game, round, time, ce_round, allocative_efficiency_round,
          n_unique_deals_round, realized_price   (one row per second with an offer)
"""
import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data_helpers import comp_equilibrium
from data_helpers.comp_equilibrium import dynamic_treatments, get_equilibrium

PREP = Path(comp_equilibrium.__file__).resolve().parent.parent / "data" / "preprocessed"
ORDERS_PER_ROUND = 80
TIME_SHARE = np.array([0.37, 0.28, 0.22, 0.13])  # share of offers per 30 s block in the lab
SHOCK_AT = 60
MAKER_CAP = 2          # units a market maker may hold
MAKER_DUMP_AT = 100    # from here a maker sells what it holds at the best bid


@dataclass(frozen=True)
class Config:
    """Settings of one simulated scenario; common_weight is the common-value dial w."""
    name: str = "lab"
    n_games: int = 200
    n_rounds: int = 5
    seed: int = 0
    orders_per_round: float = ORDERS_PER_ROUND
    shock_sd: float = 0.0
    n_speculators: int = 0
    crowd: int = 1
    common_sd: float = 0.0
    trader: str = "zi"     # "zi" (zero intelligence) or "zip" (learning)
    n_makers: int = 0
    common_weight: float | None = None   # w in [0, 1): v_i(w) = V + (1 - w) * (v_i^lab - V)


SCENARIOS = [
    Config(),
    Config(name="fewer_offers", orders_per_round=30),
    Config(name="news_shock", shock_sd=15.0),
    Config(name="speculators", n_speculators=4),
    Config(name="big_crowd", crowd=5),
    Config(name="near_common_value", common_sd=5.0),
    Config(name="learning_traders", trader="zip"),
    Config(name="market_makers", n_makers=2),
]


@functools.lru_cache(maxsize=1)
def lab_inputs():
    """Real Ikica value sets per game, and the lab's offer ratios."""
    df = pd.read_feather(PREP / "original_df.ft")
    df = df[~df["treatment"].isin(dynamic_treatments)].query("round <= 5")
    sets = []
    for _, g in df[df["round"] == 1].groupby(["treatment", "game"]):
        v = g.drop_duplicates("id")
        b = v.loc[v["side"] == "Buyer", "valuation"].to_numpy(float)
        s = v.loc[v["side"] == "Seller", "valuation"].to_numpy(float)
        if len(b) and len(s):
            (lo, hi), _, _ = get_equilibrium(v)
            sets.append((b, s, (lo + hi) / 2))
    buy, sell = df[df["side"] == "Buyer"], df[df["side"] == "Seller"]
    bid_ratio = (buy["bid"] / buy["valuation"]).to_numpy(float)
    ask_ratio = (sell["bid"] / sell["valuation"]).to_numpy(float)
    return sets, bid_ratio[np.isfinite(bid_ratio)], ask_ratio[np.isfinite(ask_ratio) & (ask_ratio < 20)]


def offer_times(rng, n):
    """Draw n sorted offer times (seconds), following the lab's share of offers per 30 s block."""
    blocks = rng.choice(4, size=n, p=TIME_SHARE / TIME_SHARE.sum())
    return np.sort(blocks * 30 + rng.integers(0, 30, size=n))


def game_values(rng, base, cfg):
    """Buyer values and seller costs for one game, changed according to the scenario."""
    buyers, sellers, ce = base
    if cfg.common_weight is not None:
        weight = float(cfg.common_weight)
        buyers = ce + (1.0 - weight) * (buyers - ce)
        sellers = ce + (1.0 - weight) * (sellers - ce)
        if cfg.crowd > 1:
            buyers = np.repeat(buyers, cfg.crowd) + rng.normal(0, 2 * (1.0 - weight), len(buyers) * cfg.crowd)
            sellers = np.repeat(sellers, cfg.crowd) + rng.normal(0, 2 * (1.0 - weight), len(sellers) * cfg.crowd)
        return np.maximum(1e-3, np.asarray(buyers, dtype=float)), np.maximum(1e-3, np.asarray(sellers, dtype=float))
    if cfg.common_sd:
        buyers = ce + rng.normal(0, cfg.common_sd, len(buyers))
        sellers = ce + rng.normal(0, cfg.common_sd, len(sellers))
    if cfg.crowd > 1:
        buyers = np.repeat(buyers, cfg.crowd) + rng.normal(0, 2, len(buyers) * cfg.crowd)
        sellers = np.repeat(sellers, cfg.crowd) + rng.normal(0, 2, len(sellers) * cfg.crowd)
    return np.maximum(1, np.round(buyers)), np.maximum(1, np.round(sellers))


def new_memory(rng, n_buyers, value, bid_ratio, ask_ratio):
    """Learning state of each real trader for one game (kept across rounds)."""
    n = len(value)
    first = np.r_[1 - rng.choice(bid_ratio, n_buyers), rng.choice(ask_ratio, n - n_buyers) - 1]
    return dict(margin=np.clip(first, 0.0, 0.9),
                beta=rng.uniform(0.1, 0.5, n), gamma=rng.uniform(0.0, 0.1, n),
                moment=np.zeros(n))


class Round:
    """One 120 s round. Real traders have ids 0..n-1 and are owners 0..n-1.
    Other robots (speculators "specK", maker quotes ("mkK", side)) keep one offer id
    (>= 10000) until that offer trades, so a new offer replaces the old one in the
    features too. After a trade the next offer gets a fresh id."""

    def __init__(self, rng, buyers, sellers, cfg, bid_ratio, ask_ratio, memory=None):
        """Set up the empty book and the trader states for one round."""
        self.rng, self.cfg = rng, cfg
        self.bid_ratio, self.ask_ratio = bid_ratio, ask_ratio
        self.nb = len(buyers)
        self.value = np.r_[buyers, sellers].astype(float)
        self.real_side = np.array(["Buyer"] * len(buyers) + ["Seller"] * len(sellers))
        self.active = np.ones(len(self.value), bool)
        self.book = {}          # offer id -> dict(side, price, row, owner)
        self.rows = []
        self.deals = []         # (time, price)
        self.final_buyers, self.sold_sellers = [], []
        self.spec_hold = {}     # speculator -> purchase price, or None
        self.maker_inv = {}     # maker -> units held
        self.spec_id = {}       # non-real owner -> id of its current offer
        self.next_spec_id = 10000
        self.mem = memory       # learning state (trader="zip"), shared across rounds

    def best(self, side):
        """Best (price, offer id) on one side of the book, or None if that side is empty."""
        offers = [(o["price"], k) for k, o in self.book.items() if o["side"] == side]
        if not offers:
            return None
        return min(offers) if side == "Seller" else max(offers)

    def withdraw(self, owner):
        """Remove every offer of this owner from the book."""
        for k in [k for k, o in self.book.items() if o["owner"] == owner]:
            del self.book[k]

    def post(self, t, offer_id, owner, side, price, valuation):
        """Record a new offer, replacing the owner's old one, and trade it if it crosses."""
        self.withdraw(owner)                                   # new offer replaces the old
        self.rows.append(dict(time=int(t), id=int(offer_id), side=side, valuation=valuation,
                              bid=float(price), match_time=np.nan))
        self.book[offer_id] = dict(side=side, price=price, row=len(self.rows) - 1, owner=owner)
        other = self.best("Seller" if side == "Buyer" else "Buyer")
        if other is None:
            return
        p, k = other
        if (side == "Buyer" and price >= p) or (side == "Seller" and price <= p):
            self.trade(t, offer_id, k, p)

    def trade(self, t, a, b, price):
        """Execute a trade between two offers and update both owners."""
        oa, ob = self.book.pop(a), self.book.pop(b)
        for o in (oa, ob):
            self.rows[o["row"]]["match_time"] = float(t)
        buy, sell = (oa, ob) if oa["side"] == "Buyer" else (ob, oa)
        self.deals.append((t, price))
        for o, role in ((buy, "buy"), (sell, "sell")):
            w = o["owner"]
            if isinstance(w, str):                             # a speculator
                self.spec_hold[w] = price if role == "buy" else None
                self.spec_id[w] = None                         # next offer gets a fresh id
            elif isinstance(w, tuple):                         # a market maker quote
                m = w[0]
                self.maker_inv[m] = self.maker_inv.get(m, 0) + (1 if role == "buy" else -1)
                self.spec_id[w] = None
            else:
                self.active[w] = False
                (self.final_buyers if role == "buy" else self.sold_sellers).append(w)

    def fresh_id(self, owner):
        """Offer id of a speculator or maker quote, creating a new one if needed."""
        if self.spec_id.get(owner) is None:
            self.spec_id[owner], self.next_spec_id = self.next_spec_id, self.next_spec_id + 1
        return self.spec_id[owner]

    def real_offer(self, t, i):
        """Post one offer of a real trader, never at a loss against its value or cost."""
        if self.cfg.trader == "zip":
            return self.zip_offer(t, i)
        v = self.value[i]
        if self.cfg.common_weight is not None:
            if self.real_side[i] == "Buyer":
                raw_bid = v * float(self.rng.choice(self.bid_ratio))
                price = min(max(1e-3, raw_bid), v)
            else:
                price = float(max(v * float(self.rng.choice(self.ask_ratio)), v))
            self.post(t, i, i, self.real_side[i], price, float(v))
            return
        if self.real_side[i] == "Buyer":
            price = min(max(1.0, round(v * self.rng.choice(self.bid_ratio))), np.floor(v))
        else:
            price = max(round(v * self.rng.choice(self.ask_ratio)), np.ceil(v))
        self.post(t, i, i, self.real_side[i], price, float(v))

    def zip_offer(self, t, i):
        """Simplified ZIP: move the price towards a market target, then post."""
        m, v, buyer = self.mem, self.value[i], self.real_side[i] == "Buyer"
        p = v * (1 - m["margin"][i]) if buyer else v * (1 + m["margin"][i])
        up, down = 1 + self.rng.uniform(0, 0.05), 1 - self.rng.uniform(0, 0.05)
        target = None
        if self.deals:
            q = self.deals[-1][1]
            if buyer:
                target = q * down if p >= q else q * up
            else:
                target = q * up if p <= q else q * down
        else:
            bb, ba = self.best("Buyer"), self.best("Seller")
            if buyer and bb and p <= bb[0]:
                target = bb[0] * up
            elif not buyer and ba and p >= ba[0]:
                target = ba[0] * down
        if target is not None:
            delta = m["beta"][i] * (target - p)
            m["moment"][i] = m["gamma"][i] * m["moment"][i] + (1 - m["gamma"][i]) * delta
            p = p + m["moment"][i]
            m["margin"][i] = np.clip(1 - p / v if buyer else p / v - 1, 0.0, 0.9)
            p = v * (1 - m["margin"][i]) if buyer else v * (1 + m["margin"][i])
        if self.cfg.common_weight is not None:
            price = min(max(1e-3, float(p)), v) if buyer else max(float(p), v)
        else:
            price = min(max(1.0, round(p)), np.floor(v)) if buyer else max(round(p), np.ceil(v))
        self.post(t, i, i, self.real_side[i], price, float(v))

    def spec_offer(self, t, s):
        """Speculator move: bid below the market, or resell the unit it holds."""
        held = self.spec_hold.get(s)
        oid = self.fresh_id(s)
        if held is None:                                       # wants to buy below the market
            bb, ba = self.best("Buyer"), self.best("Seller")
            ref = ba[0] if ba else (self.deals[-1][1] if self.deals else np.median(self.value))
            price = max(1.0, round(ref * self.rng.uniform(0.8, 0.98)))
            if bb:
                price = max(price, bb[0] + 1)
            self.post(t, oid, s, "Buyer", price, np.nan)
        else:                                                  # resell above purchase price,
            markup = self.rng.uniform(1.0, 1.15) - 0.25 * t / 120  # cutting it late in the round
            price = max(1.0, round(held * markup))
            bb = self.best("Buyer")
            if t >= 90 and bb:
                price = min(price, bb[0])                      # dump to the best bid near the end
            self.post(t, oid, s, "Seller", price, np.nan)

    def maker_quote(self, t, mk):
        """Refresh a market maker's bid and ask around the current price."""
        self.withdraw((mk, "Buyer")); self.withdraw((mk, "Seller"))
        inv = self.maker_inv.get(mk, 0)
        bb, ba = self.best("Buyer"), self.best("Seller")
        if bb and ba:
            ref = (bb[0] + ba[0]) / 2
        elif self.deals:
            ref = self.deals[-1][1]
        else:
            ref = float(np.median(self.value))
        half = ref * self.rng.uniform(0.02, 0.06)
        lean = -inv * ref * 0.02                              # holding units: quote lower
        bid = max(1.0, round(ref - half + lean))
        ask = max(bid + 1, round(ref + half + lean))
        if inv > 0 and t >= MAKER_DUMP_AT and bb:
            ask = min(ask, bb[0])                             # get rid of stock late
        if inv < MAKER_CAP and t < MAKER_DUMP_AT:
            self.post(t, self.fresh_id((mk, "Buyer")), (mk, "Buyer"), "Buyer", bid, np.nan)
        if inv > 0:
            self.post(t, self.fresh_id((mk, "Seller")), (mk, "Seller"), "Seller", ask, np.nan)

    def run(self):
        """Play the round: draw who moves at each offer time and apply the move. Returns self."""
        cfg = self.cfg
        specs = [f"spec{k}" for k in range(cfg.n_speculators)]
        makers = [("maker", f"mk{k}") for k in range(cfg.n_makers)]
        extra = 0.15 * cfg.n_speculators + 0.15 * cfg.n_makers
        n = self.rng.poisson(cfg.orders_per_round * cfg.crowd * (1 + extra))
        shocked = False
        for t in offer_times(self.rng, n):
            if cfg.shock_sd and not shocked and t >= SHOCK_AT:
                self.value = self.value + self.rng.normal(0, cfg.shock_sd)  # same move for all
                self.shock_values = self.value.copy()
                shocked = True
            pool = [int(i) for i in np.flatnonzero(self.active)] + specs + makers
            if not pool:
                break
            who = pool[self.rng.integers(len(pool))]
            if isinstance(who, tuple):
                self.maker_quote(t, who[1])
            elif isinstance(who, str):
                self.spec_offer(t, who)
            else:
                self.real_offer(t, who)
        return self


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
