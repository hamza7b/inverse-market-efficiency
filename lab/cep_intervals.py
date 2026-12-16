"""Fit the 10th and 90th percentile of the equilibrium price (CEP) and
check on held-out treatments how often the interval contains the truth (nominal 80%).

Same rows, features, row normalization and CatBoost quantile loss as the paper's
CEP GBT (lin_eval.py), with alpha = 0.1 and 0.9.

Two model sizes:
  paper_grid  the paper's grid (1 to 3 trees, learning rate <= 0.01)
  bigger      500 trees, depth 4, learning rate 0.03 (fixed in advance, not tuned)

Held out: leave one treatment out (dynamic-schedule treatments excluded, as in the
paper). Transfer: fit on all of Ikica, test on Lin et al. (2020).

Run (from ML/):
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. \
  ~/venvs/inverse-markets/bin/python cep_intervals.py
Output: lab/results/intervals/ (summary.csv, by_treatment.csv, preds.ft)
"""
from pathlib import Path

import catboost as cb
import numpy as np
import pandas as pd

import lin_eval as le
from data_helpers.preprocessors.scalers import normalize_feats
from retrain_blocks import ikica_sets, lin_sets, lin_blocks, feat_cols

OUT = Path("lab/results/intervals")
SETS = ("paper", "live", "live+running")
ALPHAS = (0.1, 0.9)


def fit(X, y, alpha, size):
    """Fit one CatBoost quantile model, with the paper's grid or a fixed bigger setting."""
    common = dict(loss_function=f"Quantile:alpha={alpha}", boost_from_average=True,
                  task_type="CPU", verbose=False, random_seed=0, allow_writing_files=False)
    if size == "bigger":
        return cb.CatBoostRegressor(iterations=500, depth=4, learning_rate=0.03, **common).fit(X, y)
    m = cb.CatBoostRegressor(grow_policy="Lossguide", **common)
    m.grid_search(le.GBT_GRID_CEP, X, y=y, cv=5, partition_random_seed=0,
                  search_by_train_test_split=True, refit=True, shuffle=True,
                  train_size=0.8, verbose=False, plot=False)
    return m


def run(train, test, feats, size):
    """Interval [lo, hi] on the price scale for each test row."""
    X, med, iqr = normalize_feats(train[feats].to_numpy(float), le.MIN_Q, le.MAX_Q)
    y = (train["ce_round"].to_numpy(float)[:, None] - med) / iqr
    Xt, mt, it = normalize_feats(test[feats].to_numpy(float), le.MIN_Q, le.MAX_Q)
    q = np.column_stack([fit(X, y.ravel(), a, size).predict(Xt) for a in ALPHAS])
    q = q * it + mt
    out = test[["treatment", "game", "round", "time", "n_unique_deals_round"]].reset_index(drop=True)
    out["treatment"] = out["treatment"].astype(str)
    out["game"] = out["game"].astype(str)
    out["ce"] = test["ce_round"].to_numpy(float)
    out["lo"], out["hi"] = q.min(1), q.max(1)
    out["crossed"] = q[:, 0] > q[:, 1]
    return out


def score(p):
    """Coverage, miss direction and width of the price intervals."""
    p = p[p["ce"] > 0]
    return pd.Series({
        "n": len(p),
        "coverage": ((p.ce >= p.lo) & (p.ce <= p.hi)).mean(),
        "truth_below": (p.ce < p.lo).mean(),
        "truth_above": (p.ce > p.hi).mean(),
        "median_width_pct": 100 * ((p.hi - p.lo) / p.ce).median(),
        "crossed": p.crossed.mean(),
    })


def main():
    """Fit 10th and 90th percentile models (leave one treatment out, and Lin transfer) and summarise."""
    OUT.mkdir(parents=True, exist_ok=True)
    sets, _ = ikica_sets()
    lin = lin_sets(lin_blocks(), le.assemble_lin_dataset())
    preds = []
    for name in SETS:
        d, feats = sets[name], feat_cols(sets[name])
        assert feats == feat_cols(lin[name])
        for size in ("paper_grid", "bigger"):
            for t in sorted(d["treatment"].unique()):
                p = run(d[d.treatment != t], d[d.treatment == t], feats, size)
                preds.append(p.assign(data="held_out_treatment", features=name, size=size))
            preds.append(run(d, lin[name], feats, size)
                         .assign(data="lin_transfer", features=name, size=size))
            print(f"done {name} {size}", flush=True)
            pd.concat(preds, ignore_index=True).to_feather(OUT / "preds.ft")

    p = pd.concat(preds, ignore_index=True)
    p["phase"] = np.where(p.n_unique_deals_round == 0, "before_first_deal", "after_first_deal")
    keys = ["data", "size", "features"]
    rows = [p.assign(phase="all"), p]
    summary = pd.concat(rows).groupby(keys + ["phase"]).apply(score).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    by_t = (p[p.data == "held_out_treatment"].groupby(keys + ["treatment"])
            .apply(score).reset_index())
    by_t.to_csv(OUT / "by_treatment.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(by_t.groupby(keys)["coverage"].agg(["min", "median", "max"]).round(3))


if __name__ == "__main__":
    main()
