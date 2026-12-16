"""Apply models trained on waiting-only (live) lab features to Kalshi and Polymarket.

Fits the models once on all of Ikica with live features (same code as lin_eval),
caches them in model_cache/ikica_live_models.pkl, then runs the same comparisons
as before so the paper-feature results and these can be put side by side:
  Kalshi:     kalshi_apply_models.summarise  -> kalshi/results/summary_live_models.json
  Polymarket: task5_apply_models.summarise   -> polymarket/results/summary_live_models.json

Run:  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts \
      ~/venvs/inverse-markets/bin/python apply_live_models.py
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import kalshi_apply_models as ka
import lin_eval as le
import task5_apply_models as t5
from live_features import build
from retrain_eval import prep

CACHE = Path("model_cache/ikica_live_models.pkl")


def live_models():
    """Return (feature names, models fitted on waiting-only features), cached on disk."""
    d = prep(build("live"))
    feats = le.feature_cols(d)
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return feats, pickle.load(f)
    np.random.seed(1)
    print("Fitting on all Ikica with waiting-only features ...", flush=True)
    models = le.fit_full_ikica_models(d, feats)
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(models, f)
    return feats, models


def main():
    """Apply the waiting-only models to the Kalshi and Polymarket features and save summaries."""
    feats, models = live_models()

    ks = {}
    for f in ("kalshi_features/KXBTC15M_level_live_k10.parquet",
              "kalshi_features/KXBTC15M_level_live_kall.parquet"):
        df = pd.read_parquet(f)
        df = df[~df["one_side_empty"]].reset_index(drop=True)
        pred = ka.predict(df, feats, models)
        pd.concat([df[["ticker", "time", "mid", "spread", "realized_price", "result"]], pred], axis=1) \
            .to_parquet(Path("kalshi/results") / (Path(f).stem + "_pred_live_models.parquet"))
        ks[Path(f).stem] = ka.summarise(df, pred)
    Path("kalshi/results/summary_live_models.json").write_text(json.dumps(ks, indent=2))

    pm = {}
    rlm, _cemh, gbt_cep, gbt_ae = models
    for f in sorted(p for p in Path("polymarket_features").glob("*.parquet")
                    if not p.name.startswith("._")):  # skip macOS metadata files
        df = pd.read_parquet(f)
        pred = t5.predict(df, feats, rlm, gbt_cep, gbt_ae)
        pm[f.stem] = t5.summarise(df, pred)
    Path("polymarket/results/summary_live_models.json").write_text(json.dumps(pm, indent=2))
    print(json.dumps({"kalshi": ks, "polymarket": pm}, indent=2))


if __name__ == "__main__":
    main()
