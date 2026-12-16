"""Retrain the paper's models on waiting-only features and compare with the paper's features.

Same data rows, same targets, same model code (lin_eval.fit_full_ikica_models),
same filter as lin_eval.load_ikica (no dynamic treatments, rounds 1-5, first 120 s).
Only the 22 order-book features differ: "running" (paper) or "live" (waiting only).

Test: 5-fold split by market (treatment, game), so a test market is never seen
in training. Errors are median absolute percentage errors, in the same buckets
as lin_eval.bucket_summary. CEMH does not use the order book, so it is the same
for both feature sets and is reported once as a reference.

Run:  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts \
      ~/venvs/inverse-markets/bin/python retrain_eval.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import lin_eval as le
from data_helpers.preprocessors.scalers import denormalize_feats, normalize_feats
from live_features import build

OUT = Path("lab/results")
N_FOLDS = 5


def prep(d):
    """Keep static treatments, rounds 1 to 5 and the first 120 seconds."""
    d = d[~d["treatment"].isin(le.DYNAMIC_TREATMENTS)]
    return d.query("round <= 5 and time <= 120").reset_index(drop=True)


def fold_ids(d, k=N_FOLDS, seed=0):
    """Assign each row a fold so that all rows of a (treatment, game) share it."""
    markets = d[["treatment", "game"]].drop_duplicates().sample(frac=1, random_state=seed)
    markets["fold"] = np.arange(len(markets)) % k
    return d.merge(markets, on=["treatment", "game"], how="left")["fold"].to_numpy()


def predict(te, feats, models):
    """Apply the four fitted lab models; returns efficiency and price predictions per row."""
    rlm_per_round, cemh_per_nd, gbt_cep, gbt_ae = models
    Xn, med, iqr = normalize_feats(te[feats].to_numpy(float), le.MIN_Q, le.MAX_Q)
    p = pd.DataFrame(index=te.index)
    p["ae_ob_rlm"] = np.nan
    for rd, mdl in rlm_per_round.items():
        sel = (te["round"] == rd).to_numpy()
        if sel.any():
            p.loc[sel, "ae_ob_rlm"] = np.clip(mdl.predict(pd.DataFrame(Xn[sel], columns=feats)).to_numpy(), 0, 1)
    p["ae_gbt"] = np.clip(gbt_ae.predict(Xn), 0, 1)
    p["cep_gbt"] = denormalize_feats(gbt_cep.predict(Xn)[:, None], med, iqr).squeeze()
    p["cep_cemh"] = np.nan
    for nd, mdl in cemh_per_nd.items():
        sel = (te["n_unique_deals_round"] == nd).to_numpy() & te["realized_price"].notna().to_numpy()
        if sel.any():
            p.loc[sel, "cep_cemh"] = mdl.predict(te.loc[sel, ["realized_price"]]).to_numpy()
    return p


def ape(pred, tgt):
    """Absolute percentage error as a fraction; NaN where the target is not positive."""
    return np.where(tgt > 0, np.abs(pred - tgt) / tgt, np.nan)


def buckets(df, col):
    """Median error overall and by round and deal count."""
    q = lambda s: float(np.nanmedian(df.loc[s, col])) if s.any() else None
    r, nd = df["round"], df["n_unique_deals_round"]
    return {"overall": q(df[col].notna()),
            "round_1_no_deals": q((r == 1) & (nd == 0)),
            "round_1_with_deals": q((r == 1) & (nd >= 1)),
            "round_ge2_no_deals": q((r > 1) & (nd == 0)),
            "round_ge2_with_deals": q((r > 1) & (nd >= 1))}


def main():
    """Cross-validate running and waiting-only features by market and save predictions and errors."""
    OUT.mkdir(exist_ok=True)
    summary = {}
    for kind in ("running", "live"):
        d = prep(build(kind))
        feats = le.feature_cols(d)
        folds = fold_ids(d)
        preds = []
        for k in range(N_FOLDS):
            t0 = time.time()
            np.random.seed(1)
            tr, te = d[folds != k], d[folds == k]
            models = le.fit_full_ikica_models(tr, feats)
            p = predict(te, feats, models)
            p["ae_target"] = te["allocative_efficiency_round"].to_numpy()
            p["ce_target"] = te["ce_round"].to_numpy()
            p[["round", "n_unique_deals_round", "treatment", "game", "time"]] = \
                te[["round", "n_unique_deals_round", "treatment", "game", "time"]].to_numpy()
            preds.append(p)
            print(f"{kind} fold {k + 1}/{N_FOLDS} done in {time.time() - t0:.0f} s", flush=True)
        p = pd.concat(preds)
        p.reset_index(drop=True).to_feather(OUT / f"cv_pred_{kind}.ft")
        for m, tgt in (("ae_ob_rlm", "ae_target"), ("ae_gbt", "ae_target"),
                       ("cep_gbt", "ce_target"), ("cep_cemh", "ce_target")):
            p[m + "_ape"] = ape(p[m].astype(float).to_numpy(), p[tgt].astype(float).to_numpy())
            summary.setdefault(m, {})[kind] = buckets(p, m + "_ape")
        summary.setdefault("gbt_cep_scaled_sd", {})[kind] = None
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
