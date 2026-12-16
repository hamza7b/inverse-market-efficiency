"""Step 3: apply the lab-trained models (paper features, not retrained) to Kalshi.

Refits the models on all of Ikica exactly as lin_eval.py does, caches them in
model_cache/, then predicts on every file in kalshi_features/.

Kalshi has trades, so unlike Polymarket all four models run:
  OB-RLM (efficiency, round-1 model), GBT AE (efficiency),
  GBT CEP (fair price), CEMH (fair price from the last trade price).
CEMH uses the lab rule for "5 deals", because Kalshi passes 5 trades in the first second.

There is no ground truth. Comparisons:
  * Fair price vs the midpoint now (distance, inside the spread or not).
  * Brier score against the result (Yes = 1, No = 0), at fixed seconds of the
    market, against two baselines: the midpoint and the last trade price.
    Lower is better. With 7 markets this is a smoke test, not evidence.
  * Does (fair price - mid) say anything about where the midpoint goes in the next 60 s?
Seconds with one side of the book empty are left out.

Run from the repo root with
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts \
  ~/venvs/inverse-markets/bin/python kalshi_apply_models.py
"""
import glob
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import lin_eval as le
from data_helpers.preprocessors.scalers import denormalize_feats, normalize_feats

PRICE_SCALE = 100.0
CHECK_SECONDS = (30, 120, 300, 600, 840)
OUT = Path("kalshi/results")
CACHE = Path("model_cache/ikica_full_models.pkl")


def fitted_models():
    """Return (feature names, lab models fitted on all of Ikica et al.), cached on disk."""
    tad = le.load_ikica()
    feats = le.feature_cols(tad)
    if CACHE.exists():
        with open(CACHE, "rb") as f:
            return feats, pickle.load(f)
    np.random.seed(1)
    print(f"Fitting on Ikica ({len(tad):,} rows). This takes a few minutes ...", flush=True)
    models = le.fit_full_ikica_models(tad, feats)
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(models, f)
    return feats, models


def predict(df, feats, models):
    """Apply the lab models to Kalshi features; prices are returned on the 0 to 1 scale."""
    rlm_per_round, cemh_per_nd, gbt_cep, gbt_ae = models
    X = df[feats].to_numpy(float)
    Xn, med, iqr = normalize_feats(X, le.MIN_Q, le.MAX_Q)
    out = pd.DataFrame(index=df.index)
    out["ae_ob_rlm"] = np.clip(rlm_per_round[1].predict(pd.DataFrame(Xn, columns=feats)).to_numpy(), 0, 1)
    out["ae_gbt"] = np.clip(gbt_ae.predict(Xn), 0, 1)
    out["cep_gbt_scaled"] = gbt_cep.predict(Xn)
    out["cep_gbt"] = denormalize_feats(out["cep_gbt_scaled"].to_numpy()[:, None], med, iqr).squeeze() / PRICE_SCALE
    nd = min(5, max(cemh_per_nd))
    out["cep_cemh"] = cemh_per_nd[nd].predict(df[["realized_price"]]).to_numpy() / PRICE_SCALE
    return out


def brier(p, y):
    """Brier score of probabilities clipped to [0, 1]."""
    return float(np.mean((np.clip(p, 0, 1) - y) ** 2))


def summarise(df, pred):
    """Compare model prices with the mid: gap, spread, forward signal and Brier score."""
    mid = df["mid"].to_numpy() / PRICE_SCALE
    spread = df["spread"].to_numpy() / PRICE_SCALE
    last = df["realized_price"].to_numpy() / PRICE_SCALE
    res = {"markets": int(df["ticker"].nunique()), "seconds": len(df)}
    for m in ("cep_gbt", "cep_cemh"):
        dev = pred[m].to_numpy() - mid
        res[f"{m}_minus_mid_median_cents"] = round(100 * float(np.nanmedian(dev)), 2)
        res[f"{m}_inside_spread_pct"] = round(100 * float(np.nanmean(np.abs(dev) <= spread / 2)), 1)
        res[f"{m}_corr_with_mid"] = round(float(pd.Series(pred[m].to_numpy()).corr(pd.Series(mid))), 3)
        # Forward: within each market, mid change over the next 60 s.
        fut = df.groupby("ticker")["mid"].shift(-60).to_numpy() / PRICE_SCALE
        ok = np.isfinite(fut) & np.isfinite(dev)
        res[f"{m}_corr_dev_vs_mid_change_60s"] = round(float(np.corrcoef(dev[ok], fut[ok] - mid[ok])[0, 1]), 3)
    res["cep_gbt_scaled_sd"] = round(float(pred["cep_gbt_scaled"].std()), 4)
    for m in ("ae_ob_rlm", "ae_gbt"):
        res[f"{m}_q10_q50_q90"] = [round(float(v), 3) for v in pred[m].quantile([0.1, 0.5, 0.9])]
    # Brier score at fixed seconds of each market.
    briers = {}
    for s in CHECK_SECONDS:
        sel = (df["time"] == s).to_numpy() & np.isfinite(df["result"].to_numpy())
        if sel.sum() == 0:
            continue
        y = df["result"].to_numpy()[sel]
        briers[s] = {"n": int(sel.sum()),
                     "mid": round(brier(mid[sel], y), 3),
                     "last_trade": round(brier(last[sel], y), 3),
                     "gbt_cep": round(brier(pred["cep_gbt"].to_numpy()[sel], y), 3),
                     "cemh": round(brier(pred["cep_cemh"].to_numpy()[sel], y), 3)}
    res["brier_by_second"] = briers
    return res


def main():
    """Apply the lab models to every Kalshi feature file and save predictions and summary."""
    OUT.mkdir(exist_ok=True)
    feats, models = fitted_models()
    summary = {}
    for f in sorted(glob.glob("kalshi_features/*.parquet")):
        name = Path(f).stem
        df = pd.read_parquet(f)
        df = df[~df["one_side_empty"]].reset_index(drop=True)
        pred = predict(df, feats, models)
        pd.concat([df[["ticker", "time", "mid", "spread", "realized_price", "result"]], pred], axis=1) \
            .to_parquet(OUT / f"{name}_pred.parquet")
        summary[name] = summarise(df, pred)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
