"""Reproduce Ikica et al.'s four lab baselines (`EMH`, `CEMH`, `OB-RLM`, `GBT`) in scikit-learn.

Reproduces `notebooks/baselines.ipynb` across all 50 canonical splits and writes
`baselines_cep.csv` and `baselines_ae.csv` under `enriched/results/`.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ENRICHED_DIR = Path(__file__).resolve().parent
if str(ENRICHED_DIR) not in sys.path:
    sys.path.insert(0, str(ENRICHED_DIR))

from ml_workers import DYNAMIC_TREATMENTS, ape_ae, ape_cep, make_splits, normalize_rows, summarize_buckets

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def main() -> None:
    """Reproduce the paper's baselines over its 50 splits."""
    cache_dir = ENRICHED_DIR / "cache"
    res_dir = ENRICHED_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_feather(cache_dir / "ikica_snapshots.ft")
    df = df.loc[~df["treatment"].isin(DYNAMIC_TREATMENTS) & (df["round"] <= 5) & (df["time"] <= 120)].reset_index(drop=True)

    qcols = [c for c in df.columns if c.startswith("running_")]
    dummies = pd.get_dummies(df[["feedback_setting", "price_rule"]], dtype=float)
    dummy_cols = dummies.columns.tolist()
    df = pd.concat([df, dummies], axis=1)

    splits = make_splits(df)
    X_q_all, med_all, iqr_all = normalize_rows(df[qcols].to_numpy())
    X_ae_all, _, _ = normalize_rows(df[qcols + ["realized_price"]].to_numpy())

    rd_arr = df["round"].to_numpy()
    nd_arr = df["n_unique_deals_round"].to_numpy()
    fb_arr = df["feedback_setting"].to_numpy()
    y_cep_all = df["ce_round"].to_numpy()
    y_ae_all = df["allocative_efficiency_round"].to_numpy()
    eval_mask = (rd_arr < 5) & (nd_arr < 6)

    summary_cep, summary_ae = {}, {}

    # 1. EMH
    rds_l, nds_l, c_l, a_l = [], [], [], []
    for _, te_m in splits:
        te = df.loc[te_m & eval_mask]
        rds_l.append(te["round"].to_numpy())
        nds_l.append(te["n_unique_deals_round"].to_numpy())
        c_l.append(ape_cep(te["ce_round"].to_numpy(), te["realized_price"].to_numpy()))
        a_l.append(ape_ae(te["allocative_efficiency_round"].to_numpy(), np.ones(len(te))))
    summary_cep["EMH"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(c_l))
    summary_ae["EMH"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(a_l))

    # 2. CEMH
    rds_l, nds_l, c_l, a_l = [], [], [], []
    n_deals = range(0, 6)
    for tr_m, te_m in splits:
        tr_all = df.loc[tr_m]
        te_all = df.loc[te_m & eval_mask].copy()
        pred_cep = np.zeros(len(te_all))
        for nd in n_deals:
            if nd == 0:
                continue
            tr_nd = tr_all[tr_all["n_unique_deals_round"] == nd]
            for (pr, fb), te_idx in te_all[te_all["n_unique_deals_round"] == nd].groupby(["price_rule", "feedback_setting"]).groups.items():
                tr_g = tr_nd[(tr_nd["price_rule"] == pr) & (tr_nd["feedback_setting"] == fb)]
                x_tr, y_tr = tr_g[["realized_price"]].to_numpy(), tr_g["ce_round"].to_numpy()
                x_te = te_all.loc[te_idx, ["realized_price"]].to_numpy()
                pos = te_all.index.get_indexer(te_idx)
                if len(tr_g) >= 2 and np.any(x_tr != 0):
                    pred_cep[pos] = HuberRegressor(fit_intercept=False, max_iter=100, tol=1e-3).fit(x_tr, y_tr).predict(x_te)

        ae_lookup = (
            tr_all.groupby(["treatment", "game", "feedback_setting", "price_rule", "round"])["allocative_efficiency_round"]
            .first()
            .groupby(["feedback_setting", "price_rule", "round"])
            .median()
        )
        pred_ae = te_all.set_index(["feedback_setting", "price_rule", "round"]).index.map(ae_lookup).to_numpy(dtype=float)

        rds_l.append(te_all["round"].to_numpy())
        nds_l.append(te_all["n_unique_deals_round"].to_numpy())
        c_l.append(ape_cep(te_all["ce_round"].to_numpy(), pred_cep))
        a_l.append(ape_ae(te_all["allocative_efficiency_round"].to_numpy(), pred_ae))
    summary_cep["CEMH"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(c_l))
    summary_ae["CEMH"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(a_l))

    # 3. OB-RLM
    X_ae_full = np.c_[X_ae_all, nd_arr]
    rds_l, nds_l, c_l, a_l = [], [], [], []
    for tr_m, te_m in splits:
        for rd in range(1, 5):
            m_tr = tr_m & (rd_arr <= rd)
            m_te = te_m & (rd_arr == rd) & (nd_arr < 6)
            y_tr_cep = (y_cep_all[m_tr] - med_all[m_tr]) / iqr_all[m_tr]
            est_cep = make_pipeline(StandardScaler(with_mean=False), HuberRegressor(fit_intercept=False, max_iter=100, tol=1e-3))
            pred_cep = est_cep.fit(X_q_all[m_tr], y_tr_cep).predict(X_q_all[m_te]) * iqr_all[m_te] + med_all[m_te]

            pred_ae = np.zeros(m_te.sum())
            te_fb = fb_arr[m_te]
            for fb in np.unique(te_fb):
                ftr = m_tr & (fb_arr == fb)
                fte = te_fb == fb
                est_ae = make_pipeline(StandardScaler(), HuberRegressor(max_iter=100, tol=1e-3))
                pred_ae[fte] = np.clip(est_ae.fit(X_ae_full[ftr], y_ae_all[ftr]).predict(X_ae_full[m_te][fte]), 0.0, 1.0)

            rds_l.append(rd_arr[m_te])
            nds_l.append(nd_arr[m_te])
            c_l.append(ape_cep(y_cep_all[m_te], pred_cep))
            a_l.append(ape_ae(y_ae_all[m_te], pred_ae))
    summary_cep["OB-RLM"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(c_l))
    summary_ae["OB-RLM"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(a_l))

    # 4. GBT (31 features)
    X_gbt_all = np.hstack([X_q_all, df[dummy_cols + ["n_unique_deals_round", "round"]].to_numpy(dtype=float)])
    rds_l, nds_l, c_l, a_l = [], [], [], []
    for tr_m, te_m in splits:
        m_te = te_m & eval_mask
        y_tr_cep = (y_cep_all[tr_m] - med_all[tr_m]) / iqr_all[tr_m]
        gbt_cep = HistGradientBoostingRegressor(loss="absolute_error", max_iter=100, max_depth=4, learning_rate=0.05, early_stopping=False, random_state=0)
        pred_cep = gbt_cep.fit(X_gbt_all[tr_m], y_tr_cep).predict(X_gbt_all[m_te]) * iqr_all[m_te] + med_all[m_te]

        gbt_ae = HistGradientBoostingRegressor(loss="absolute_error", max_iter=100, max_depth=5, learning_rate=0.05, early_stopping=False, random_state=0)
        pred_ae = np.clip(gbt_ae.fit(X_gbt_all[tr_m], y_ae_all[tr_m]).predict(X_gbt_all[m_te]), 0.0, 1.0)

        rds_l.append(rd_arr[m_te])
        nds_l.append(nd_arr[m_te])
        c_l.append(ape_cep(y_cep_all[m_te], pred_cep))
        a_l.append(ape_ae(y_ae_all[m_te], pred_ae))
    summary_cep["GBT"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(c_l))
    summary_ae["GBT"] = summarize_buckets(np.concatenate(rds_l), np.concatenate(nds_l), np.concatenate(a_l))

    cep_df = pd.DataFrame(summary_cep).T.round(2)
    cep_df.index.name = "Model"
    ae_df = pd.DataFrame(summary_ae).T.round(2)
    ae_df.index.name = "Model"

    cep_df.to_csv(res_dir / "baselines_cep.csv")
    ae_df.to_csv(res_dir / "baselines_ae.csv")
    print("=== Baselines CE Price Median APE (%) ===\n", cep_df)
    print("\n=== Baselines Allocative Efficiency Median APE (%) ===\n", ae_df)


if __name__ == "__main__":
    main()
