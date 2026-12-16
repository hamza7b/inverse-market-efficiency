"""Task 5: apply the lab-trained order-book models to Polymarket feature windows.

Refits the models on all of Ikica exactly as lin_eval.py does (same function),
then predicts on each converter output in polymarket_features/.

Models that can run without trades:
  OB-RLM (efficiency, round-1 model), GBT CEP (price), GBT AE (efficiency).
CEMH needs a last deal price, so it is skipped.

There is no ground truth. Comparisons:
  * EMH baselines: price = current midpoint, efficiency = 1.
  * Price prediction vs the midpoint now (how far, and inside the spread or not).
  * Does (prediction - mid) say anything about where the midpoint goes next?
    Correlation with the mid change over the next 10 and 60 minutes, against
    a no-skill reference of 0.

Run from the repo root with
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts \
  ~/venvs/inverse-markets/bin/python task5_apply_models.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

import lin_eval as le  # from the repo's scripts/ folder
from data_helpers.preprocessors.scalers import denormalize_feats, normalize_feats

PRICE_SCALE = 100.0  # converter default, predictions are divided back to 0-1 prices
HORIZONS_S = (600, 3600)
OUT = Path("polymarket/results")


def predict(df, feats, rlm_per_round, gbt_cep, gbt_ae):
    """Apply the lab models to Polymarket features."""
    X = df[feats].to_numpy(float)
    Xn, med, iqr = normalize_feats(X, le.MIN_Q, le.MAX_Q)
    sub = pd.DataFrame(Xn, columns=feats)
    out = pd.DataFrame(index=df.index)
    out["ae_ob_rlm"] = np.clip(rlm_per_round[1].predict(sub).to_numpy(), 0, 1)
    out["ae_gbt"] = np.clip(gbt_ae.predict(Xn), 0, 1)
    cep = denormalize_feats(gbt_cep.predict(Xn)[:, None], med, iqr).squeeze()
    out["cep_gbt"] = cep / PRICE_SCALE
    out["cep_gbt_scaled"] = gbt_cep.predict(Xn)  # position relative to the quotes
    return out


def summarise(df, pred):
    """Compare model price with the mid."""
    mid = df["mid"].to_numpy() / PRICE_SCALE
    spread = df["spread"].to_numpy() / PRICE_SCALE
    cep = pred["cep_gbt"].to_numpy()
    dev = cep - mid
    res = {
        "cep_minus_mid_median_cents": 100 * np.median(dev),
        "cep_minus_mid_abs_median_cents": 100 * np.median(np.abs(dev)),
        "cep_inside_spread_pct": 100 * np.mean(np.abs(dev) <= spread / 2),
        "cep_scaled_median": float(np.median(pred["cep_gbt_scaled"])),
        "cep_within_window_sd_cents": 100 * float(
            pd.Series(cep).groupby(df["window_id"].to_numpy()).std().median()),
        "corr_cep_mid_levels": float(np.corrcoef(cep, mid)[0, 1]),
    }
    # Forward test: rows are one per second, consecutive over the whole day.
    for h in HORIZONS_S:
        fut = pd.Series(mid).shift(-h).to_numpy()
        ok = np.isfinite(fut)
        res[f"corr_dev_vs_mid_change_{h // 60}min"] = float(np.corrcoef(dev[ok], fut[ok] - mid[ok])[0, 1])
    for m in ("ae_ob_rlm", "ae_gbt"):
        q = pred[m].quantile([0.1, 0.5, 0.9])
        res[f"{m}_q10_q50_q90"] = [round(float(v), 3) for v in q]
    # Calm hours vs evening news hours (task 1: 03:00-14:00 vs 20:00-24:00 UTC).
    hour = df["window_start"].dt.hour
    for name, mask in (("calm", hour.between(3, 13)), ("evening", hour >= 20)):
        res[f"{name}_ae_gbt_median"] = float(pred.loc[mask, "ae_gbt"].median())
        res[f"{name}_cep_minus_mid_abs_median_cents"] = 100 * float(np.median(np.abs(dev[mask.to_numpy()])))
    return res


def main():
    """Fit on Ikica, apply to every feature file and save the summary."""
    np.random.seed(1)
    OUT.mkdir(exist_ok=True)
    tad = le.load_ikica()
    feats = le.feature_cols(tad)
    print(f"Ikica rows {len(tad):,}, features {len(feats)}. Fitting ...", flush=True)
    rlm_per_round, _cemh, gbt_cep, gbt_ae = le.fit_full_ikica_models(tad, feats)

    summary = {}
    for f in sorted(glob.glob("polymarket_features/*.parquet")):
        name = Path(f).stem
        df = pd.read_parquet(f)
        pred = predict(df, feats, rlm_per_round, gbt_cep, gbt_ae)
        pd.concat([df[["window_id", "window_start", "time", "mid", "spread"]], pred], axis=1) \
            .to_parquet(OUT / f"{name}_pred.parquet")
        summary[name] = summarise(df, pred)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
