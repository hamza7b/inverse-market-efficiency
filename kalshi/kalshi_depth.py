"""Does the lab model's result on Kalshi depend on how many book levels it is given?

Same markets, minutes and scoring as kalshi_models_eval.py (run its `panel` and `fit` stages
first). Features are rebuilt with the best 5, 10, 20 and all levels per side. 10 and all must
reproduce the earlier predictions exactly. Output: kalshi/results/depth/
"""
from pathlib import Path

import numpy as np
import pandas as pd

import kalshi_apply_models as ka
from kalshi_load import read_polls, yes_book
from kalshi_models_eval import BOOKS, COLS, OUT as BASE, q_level, score
import pickle

OUT = Path("kalshi/results/depth")
DEPTHS = {"5": 5, "10": 10, "20": 20, "all": None}
MODELS = {"lab_paper": "model_cache/ikica_full_models.pkl",
          "lab_live": "model_cache/ikica_live_models.pkl"}


def features(panel):
    """One column per depth and feature, at the same poll the panel used."""
    rows = {d: [None] * len(panel) for d in DEPTHS}
    levels = []
    for t, g in panel.groupby("ticker", sort=False):
        polls = read_polls(BOOKS / f"{t}.jsonl.gz")
        poll_t = np.array([p["t"] for p in polls])
        for i, r in g.iterrows():
            j = np.searchsorted(poll_t, r.open_ms + 60000 * r.minute, side="right") - 1
            bp, bs, ap, as_ = yes_book(polls[j])
            levels += [len(bp), len(ap)]
            for d, k in DEPTHS.items():
                rows[d][i] = np.r_[q_level(bp[:k] * 100, bs[:k], False), q_level(ap[:k] * 100, as_[:k], False)]
    return {d: pd.DataFrame(np.vstack(v), columns=COLS) for d, v in rows.items()}, np.array(levels)


def main():
    """Score the lab models when given different numbers of book levels per side."""
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(BASE / "panel_features.parquet").reset_index(drop=True)
    old = pd.read_csv(BASE / "panel_minutes.csv")
    assert (old.ticker == panel.ticker).all() and (old.minute == panel.minute).all()
    X, levels = features(panel)
    ok = panel.mid.notna()
    preds = panel[["ticker", "minute", "y", "mid"]].copy()
    for name, path in MODELS.items():
        with open(path, "rb") as f:
            models = pickle.load(f)
        for d in DEPTHS:
            x = X[d].copy()
            x["realized_price"] = panel.last_trade.fillna(panel.mid * 100).fillna(50)
            p = pd.Series(np.nan, index=panel.index)
            p[ok] = ka.predict(x[ok], COLS, models)["cep_gbt"].to_numpy()
            preds[f"{name}_{d}"] = p.clip(0, 1)
        for d, col in (("10", name), ("all", name + "_kall")):
            diff = np.nanmax(np.abs(preds[f"{name}_{d}"] - old[col]))
            print(f"check {name} depth {d} against earlier run: max difference {diff:.2e}")
            assert diff < 1e-9
    names = [c for c in preds.columns if c.startswith("lab_")]
    per_min, pooled, _, _ = score(preds, ["mid"] + names)
    gap = {n: (preds[n] - preds.mid)[ok] * 100 for n in names}
    pooled["median_gap_c"] = [gap[m].median() if m in gap else 0.0 for m in pooled.model]
    pooled["p10_gap_c"] = [gap[m].quantile(.1) if m in gap else 0.0 for m in pooled.model]
    pooled["p90_gap_c"] = [gap[m].quantile(.9) if m in gap else 0.0 for m in pooled.model]
    preds.to_csv(OUT / "predictions.csv", index=False)
    per_min.to_csv(OUT / "scores_by_minute.csv", index=False)
    pooled.to_csv(OUT / "scores_all_minutes.csv", index=False)
    print(f"levels per side in the book: median {np.median(levels):.0f}, "
          f"10th {np.quantile(levels, .1):.0f}, 90th {np.quantile(levels, .9):.0f}")
    pd.set_option("display.width", 200)
    print(pooled[["model", "markets", "median_gap_c", "p10_gap_c", "p90_gap_c", "brier",
                  "d_brier", "d_brier_lo", "d_brier_hi"]].round(4).to_string(index=False))
    sig = per_min[(per_min.model != "mid") & ((per_min.d_brier_lo > 0) | (per_min.d_brier_hi < 0))]
    print("minutes where the interval against the mid excludes 0:")
    print(sig[["model", "minute", "n", "d_brier", "d_brier_lo", "d_brier_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
