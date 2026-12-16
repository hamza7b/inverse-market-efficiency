"""Descriptive statistics of the four real markets: sizes, trading phase, empty book sides,
the model inputs after the paper's normalisation, the lab targets and the Kalshi outcomes.

Inputs (no model is fitted): Ikica and Lin snapshots from the paper's repository (scripts/lin_eval.py),
OMIE contracts at the primary checkpoint (electricity/results/followup/checkpoints.csv) and the
recorded Kalshi panel (kalshi/results/models_eval/panel_features.parquet, best 10 levels).
Output: data_overview/results/*.csv and fig_feature_profiles.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lin_eval as le
from data_helpers.preprocessors.scalers import normalize_feats

OUT = Path("data_overview/results")
QCOLS = [f"running_{side}_bid_quant_{q:02d}" for side in ("buyer", "seller") for q in range(11)]
OMIE_CHECKPOINT = "legacy_open_5m"  # primary checkpoint of the OMIE results


def load_markets():
    """One frame per market: market id, raw 22 quantiles, deals so far, and whether both sides are quoted."""
    ik = le.load_ikica()
    ik = ik.assign(market=ik.treatment + "/" + ik.game.astype(str) + "/" + ik["round"].astype(str),
                   deals=ik.n_unique_deals_round)
    lin = le.assemble_lin_dataset(cache=True)
    lin = lin.assign(market=lin.treatment.astype(str) + "/" + lin["round"].astype(str), deals=lin.n_unique_deals_round)
    om = pd.read_csv("electricity/results/followup/checkpoints.csv")
    om = om[om.checkpoint.eq(OMIE_CHECKPOINT)].assign(market=lambda d: d.contract_id.astype(str), deals=lambda d: d.n_trades)
    ka = pd.read_parquet("kalshi/results/models_eval/panel_features.parquet")
    ka = ka.rename(columns={f"k10__{c}": c for c in QCOLS}).assign(market=lambda d: d.ticker, deals=lambda d: d.n_trades)
    out = {}
    for name, d in (("lab (Ikica)", ik), ("lab (Lin)", lin), ("OMIE", om), ("Kalshi", ka)):
        x = d[QCOLS].to_numpy(float)
        if name == "OMIE":  # prices can be zero or negative, so use the order counts
            buy, sell = d.n_bids.to_numpy() > 0, d.n_asks.to_numpy() > 0
        else:  # the features encode an empty side as zeros
            buy, sell = (x[:, :11] > 0).any(1), (x[:, 11:] > 0).any(1)
        out[name] = dict(x=x, market=d.market.to_numpy(), deals=d.deals.to_numpy(float), two_sided=buy & sell)
    return out, ik


def overview(markets):
    """Table of sizes, phase, empty sides and the normalised gap between the two sides."""
    rows = []
    for name, m in markets.items():
        xn, _, _ = normalize_feats(m["x"][m["two_sided"]], le.MIN_Q, le.MAX_Q)
        gap = xn[:, 16] - xn[:, 5]  # median seller quote minus median buyer quote, in the model's scale
        rows.append({"market": name, "markets": len(np.unique(m["market"])), "snapshots": len(m["x"]),
                     "no_trade_yet_pct": 100 * np.mean(m["deals"] == 0),
                     "one_side_empty_pct": 100 * np.mean(~m["two_sided"]),
                     "side_gap_median": np.median(gap), "side_gap_q25": np.quantile(gap, .25),
                     "side_gap_q75": np.quantile(gap, .75), "side_gap_negative_pct": 100 * np.mean(gap < 0),
                     # share of two-sided snapshots with the single most common normalised book
                     "most_common_shape_pct": 100 * np.unique(xn.round(6), axis=0, return_counts=True)[1].max() / len(xn)})
    return pd.DataFrame(rows)


def feature_profiles(markets):
    """Median and quartiles of each normalised input, two-sided snapshots."""
    rows = []
    for name, m in markets.items():
        xn, _, _ = normalize_feats(m["x"][m["two_sided"]], le.MIN_Q, le.MAX_Q)
        q = np.quantile(xn, [.25, .5, .75], axis=0)
        rows += [{"market": name, "feature": c, "q25": a, "median": b, "q75": e} for c, a, b, e in zip(QCOLS, *q)]
    return pd.DataFrame(rows)


def lab_targets(ik):
    """Target distributions in the lab: efficiency per round, snapshots per evaluation bucket."""
    rounds = ik.groupby(["treatment", "game", "round"]).agg(eff=("allocative_efficiency_round", "first"),
                                                          ce=("ce_round", "first"))
    lin = le.load_lin_market_targets()
    rows = []
    for name, eff in (("lab (Ikica)", rounds.eff.to_numpy(float)), ("lab (Lin)", lin.allocative_efficiency_round.to_numpy(float))):
        eff = eff[np.isfinite(eff)]
        rows += [dict(data=name, metric="rounds", value=len(eff)),
                 dict(data=name, metric="efficiency_median", value=np.median(eff)),
                 dict(data=name, metric="efficiency_q10", value=np.quantile(eff, .10)),
                 dict(data=name, metric="efficiency_ge_0.95_pct", value=100 * np.mean(eff >= .95)),
                 dict(data=name, metric="efficiency_eq_1_pct", value=100 * np.mean(eff >= 1 - 1e-9))]
    # Buckets of the paper's evaluation (rounds 1-4, fewer than 6 deals), as in the report's tables.
    ev = ik[(ik["round"] < 5) & (ik.n_unique_deals_round < 6)]
    bucket = (pd.Series(np.where(ev["round"].eq(1), "R1", "R2-4"))
              + np.where(ev.n_unique_deals_round.eq(0), ", 0 deals", ", >=1 deals"))
    for b, n in bucket.value_counts().sort_index().items():
        rows.append(dict(data="lab (Ikica)", metric=f"snapshots_pct {b}", value=100 * n / len(ev)))
    return pd.DataFrame(rows)


def correlation(markets):
    """Collinearity of the 22 normalised lab inputs (two-sided snapshots)."""
    m = markets["lab (Ikica)"]
    xn, _, _ = normalize_feats(m["x"][m["two_sided"]], le.MIN_Q, le.MAX_Q)
    c = np.abs(np.corrcoef(xn, rowvar=False))
    iu = np.triu_indices(11, 1)
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(xn, rowvar=False)))[::-1]
    return pd.DataFrame([dict(metric="median_abs_corr_within_buyer", value=np.median(c[:11, :11][iu])),
                         dict(metric="median_abs_corr_within_seller", value=np.median(c[11:, 11:][iu])),
                         dict(metric="median_abs_corr_between_sides", value=np.median(c[:11, 11:])),
                         dict(metric="variance_share_first_3_components_pct", value=100 * ev[:3].sum() / ev.sum())])


def kalshi_outcomes():
    """Share of contracts that settled YES."""
    settled = json.loads(Path("kalshi/calib/markets.json").read_text())
    pan = pd.read_parquet("kalshi/results/models_eval/panel_features.parquet").groupby("ticker").y.first()
    return pd.DataFrame([dict(sample="settled markets (calibration)", markets=len(settled),
                              yes_pct=100 * np.mean([m["result"] == "yes" for m in settled])),
                         dict(sample="recorded markets (models)", markets=len(pan), yes_pct=100 * pan.mean())])


def plot(prof):
    """Median normalised input per feature and market, with the interquartile band."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(QCOLS))
    for name, g in prof.groupby("market", sort=False):
        color = None
        for side in (slice(0, 11), slice(11, 22)):  # buyer and seller sides drawn separately
            h = g.iloc[side]
            line, = ax.plot(x[side], h["median"], marker="o", ms=3, color=color, label=None if color else name)
            color = line.get_color()
            ax.fill_between(x[side], h["q25"], h["q75"], color=color, alpha=.15)
    ax.axvline(10.5, color="grey", lw=.8)
    ax.set_xticks(x, [f"B{q}" for q in range(0, 101, 10)] + [f"S{q}" for q in range(0, 101, 10)], fontsize=7)
    ax.set_xlabel("quote quantile (B: buyers, S: sellers, %)")
    ax.set_ylabel("normalised value")
    ax.set_ylim(-4, 4)  # tails beyond +-4 are cut; the CSV has the full values
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_feature_profiles.png", dpi=200)
    plt.close(fig)


def main():
    """Write the tables and the figure."""
    OUT.mkdir(parents=True, exist_ok=True)
    markets, ik = load_markets()
    tables = {"markets": overview(markets), "feature_profiles": feature_profiles(markets),
              "lab_targets": lab_targets(ik), "lab_feature_correlation": correlation(markets),
              "kalshi_outcomes": kalshi_outcomes()}
    for name, t in tables.items():
        t.round(4).to_csv(OUT / f"{name}.csv", index=False)
        if name != "feature_profiles":
            print(f"\n{name}\n{t.round(3).to_string(index=False)}")
    plot(tables["feature_profiles"])


if __name__ == "__main__":
    main()
