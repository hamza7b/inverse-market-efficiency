"""Evaluate teammate's 70-col RICH_COLUMNS schema, GBT/GRU CV tuning, stats tests, and LOBO ablation.

Pure-Python counterpart to `enriched/notebooks/ml.ipynb`: runs 2-stage 5-fold GroupKFold CV
strictly inside Split 0's training games (which appear in the test sets of other splits), evaluates 7 models across the 50 canonical splits,
computes paired 89-game clustered and 50-split Wilcoxon + bootstrap significance tests,
runs 50-split LOBO block ablations, and writes CSV/JSON tables and 300-DPI PNG figures under
`enriched/results/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

ENRICHED_DIR = Path(__file__).resolve().parent
if str(ENRICHED_DIR) not in sys.path:
    sys.path.insert(0, str(ENRICHED_DIR))

from ml_workers import (
    DYNAMIC_TREATMENTS,
    ape_ae,
    ape_cep,
    cv_gbt_fold,
    cv_gru_fold,
    cv_linear_fold,
    fit_gbt_split,
    fit_gru_split,
    fit_linear_split,
    make_splits,
    summarize_buckets,
)

warnings.filterwarnings("ignore")

CANONICAL_COLUMNS = [f"canonical_{side}_q{q:02d}" for side in ("buy", "sell") for q in range(11)]
RICH_COLUMNS = (
    CANONICAL_COLUMNS
    + [f"{blk}_{side}_q{q:02d}" for blk in ("waiting", "executed") for side in ("buy", "sell") for q in range(11)]
    + ["has_waiting_buy", "has_waiting_sell", "has_executed_buy", "has_executed_sell"]
)
N_JOBS = min(8, os.cpu_count() or 4)


def block_of(col: str) -> str:
    """Feature block of a column name."""
    if col.startswith("canonical_"):
        return "Canonical"
    if col.startswith("waiting_"):
        return "Waiting"
    if col.startswith("executed_"):
        return "Executed"
    return "Presence Flags"


def pack_round_sequences(data: pd.DataFrame, med: np.ndarray, iqr: np.ndarray, y_cep: np.ndarray, y_ae: np.ndarray, rds: np.ndarray, nds: np.ndarray, gids: np.ndarray):
    """Pack per-round causal sequences (445 rounds, max_len<=96) sorted by time."""
    rounds_df = data[["treatment", "game", "round"]].drop_duplicates().sort_values(["treatment", "game", "round"]).reset_index(drop=True)
    r_map = {(t, int(g), int(r)): idx for idx, (t, g, r) in enumerate(zip(rounds_df["treatment"], rounds_df["game"], rounds_df["round"]))}
    n_rounds = len(rounds_df)
    max_len = int(data.groupby(["treatment", "game", "round"]).size().max())

    seq_orig_idx = np.full((n_rounds, max_len), -1, dtype=np.int64)
    seq_mask = np.zeros((n_rounds, max_len), dtype=bool)
    for (t, g, r), sub in data.groupby(["treatment", "game", "round"], sort=False):
        ri = r_map[(t, int(g), int(r))]
        sub_s = sub.sort_values("time")
        seq_len = len(sub_s)
        seq_orig_idx[ri, :seq_len] = sub_s.index.to_numpy()
        seq_mask[ri, :seq_len] = True

    safe = np.where(seq_mask, seq_orig_idx, 0)
    med_s = np.where(seq_mask, med[safe], 0.0).astype(np.float32)
    iqr_s = np.where(seq_mask, iqr[safe], 1.0).astype(np.float32)
    yc_s = np.where(seq_mask, y_cep[safe], 1.0).astype(np.float32)
    ya_s = np.where(seq_mask, y_ae[safe], 0.0).astype(np.float32)
    rd_s = np.where(seq_mask, rds[safe], 0)
    nd_s = np.where(seq_mask, nds[safe], 0)
    gid_s = np.where(seq_mask, gids[safe], -1)
    eval_s = seq_mask & (rd_s < 5) & (nd_s < 6)
    return rounds_df, seq_orig_idx, seq_mask, eval_s, med_s, iqr_s, yc_s, ya_s, rd_s, nd_s, gid_s


def _safe_wilcoxon(diff: np.ndarray) -> float:
    """Wilcoxon p-value, 1 if all differences are zero."""
    if len(diff) == 0 or np.all(diff == 0):
        return 1.0
    _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(p_val)


def run_paired_tests(contrasts, game_store, split_store, n_boot: int = 2000) -> pd.DataFrame:
    """Game and split level paired tests with bootstrap intervals."""
    rng = np.random.default_rng(42)
    rows = []
    for chal, ref in contrasts:
        dg = game_store[chal] - game_store[ref]
        ds = split_store[chal] - split_store[ref]
        p_game = _safe_wilcoxon(dg)
        p_split = _safe_wilcoxon(ds)
        boot = np.median(rng.choice(dg, size=(n_boot, len(dg)), replace=True), axis=1)
        ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
        rows.append({
            "Contrast (Challenger vs Reference)": f"{chal} vs {ref}",
            "Game Med Δ (pp)": round(float(np.median(dg)), 3),
            "95% Boot CI (pp)": f"[{ci_lo:+.3f}, {ci_hi:+.3f}]",
            "Game Wins (/89)": int((dg < 0).sum()),
            "Wilcoxon p (89 games)": p_game,
            "Split Med Δ (pp)": round(float(np.median(ds)), 3),
            "Split Wins (/50)": int((ds < 0).sum()),
            "Wilcoxon p (50 splits)": p_split,
        })
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast ~30s 2-split / compact-grid smoke test instead of the full 50-split pipeline.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for CSV/JSON tables and PNG figures (default: enriched/results).",
    )
    return p.parse_args()


def main() -> None:
    """Tune, evaluate and compare the 70-feature models and write tables and figures."""
    args = parse_args()
    smoke = bool(args.smoke)
    t_all = time.perf_counter()
    cache_dir = ENRICHED_DIR / "cache"
    res_dir = args.out_dir if args.out_dir is not None else (ENRICHED_DIR / "results")
    res_dir.mkdir(parents=True, exist_ok=True)

    ikica_snaps = pd.read_feather(cache_dir / "ikica_snapshots.ft")
    qcols = [c for c in ikica_snaps.columns if c.startswith("running_")]
    npz = np.load(cache_dir / "ikica_teammate_blocks.npz")
    rev_raw, wait_raw, exec_raw, flags_raw = npz["revealed"], npz["waiting"], npz["executed"], npz["flags"]

    canon_diff = float(np.max(np.abs(rev_raw - ikica_snaps[qcols].to_numpy(float))))
    assert canon_diff < 1e-9, f"Canonical mismatch: {canon_diff}"

    static_mask = (~ikica_snaps["treatment"].isin(DYNAMIC_TREATMENTS)) & (ikica_snaps["round"] <= 5) & (ikica_snaps["time"] <= 120)
    idx_static = np.flatnonzero(static_mask.to_numpy())
    df = ikica_snaps.loc[static_mask].reset_index(drop=True)
    rev_s, wait_s, exec_s, flg_s = rev_raw[idx_static], wait_raw[idx_static], exec_raw[idx_static], flags_raw[idx_static]

    med_all = np.median(rev_s, axis=1)
    iqr_all = np.quantile(rev_s, 0.65, axis=1) - np.quantile(rev_s, 0.35, axis=1)
    iqr_all = np.where(iqr_all == 0, 1.0, iqr_all)

    X_canon = ((rev_s - med_all[:, None]) / iqr_all[:, None]).astype(np.float32)
    Xw = (wait_s - med_all[:, None]) / iqr_all[:, None]
    Xw[:, :11] *= flg_s[:, 0:1]
    Xw[:, 11:] *= flg_s[:, 1:2]
    Xe = (exec_s - med_all[:, None]) / iqr_all[:, None]
    Xe[:, :11] *= flg_s[:, 2:3]
    Xe[:, 11:] *= flg_s[:, 3:4]

    X_sep = np.hstack([Xw, Xe, flg_s]).astype(np.float32)
    X_rich = np.hstack([X_canon, Xw, Xe, flg_s]).astype(np.float32)
    assert X_rich.shape == (len(df), 70) and np.isfinite(X_rich).all()

    dummies = pd.get_dummies(df[["feedback_setting", "price_rule"]], dtype=float)
    dummy_cols = dummies.columns.tolist()
    df = pd.concat([df, dummies], axis=1)
    X_base = np.hstack([X_canon, df[dummy_cols + ["n_unique_deals_round", "round"]].to_numpy(dtype=np.float32)]).astype(np.float32)

    splits = make_splits(df, n_samples=(2 if smoke else 50))
    tg_keys = list(zip(df["treatment"], df["game"].astype(int)))
    uniq_tg = sorted(set(tg_keys))
    tg_to_gid = {k: i for i, k in enumerate(uniq_tg)}
    game_id_arr = np.fromiter((tg_to_gid[k] for k in tg_keys), dtype=np.int64, count=len(df))
    n_games = len(uniq_tg)

    rd_arr = df["round"].to_numpy()
    nd_arr = df["n_unique_deals_round"].to_numpy()
    y_cep_all = df["ce_round"].to_numpy()
    y_ae_all = df["allocative_efficiency_round"].to_numpy()
    eval_mask = (rd_arr < 5) & (nd_arr < 6)

    rounds_df, seq_orig_idx, seq_mask, eval_seq, med_seq, iqr_seq, y_cep_seq, y_ae_seq, rd_seq, nd_seq, gid_seq = pack_round_sequences(
        df, med_all, iqr_all, y_cep_all, y_ae_all, rd_arr, nd_arr, game_id_arr
    )
    round_tg = list(zip(rounds_df["treatment"], rounds_df["game"].astype(int)))
    split_tr_sets = [set(zip(df.loc[tr_m, "treatment"], df.loc[tr_m, "game"].astype(int))) for tr_m, _ in splits]
    safe_idx = np.where(seq_mask, seq_orig_idx, 0)

    # --- 1. 2-Stage GroupKFold CV strictly inside Split 0's training games ---
    n_cv_folds = 2 if smoke else 5
    tr_m0, _ = splits[0]
    tr_idx0 = np.flatnonzero(tr_m0)
    tg_row0 = (df.loc[tr_idx0, "treatment"] + "_" + df.loc[tr_idx0, "game"].astype(str)).to_numpy()
    folds_row = [(tr_idx0[tr], tr_idx0[va]) for tr, va in GroupKFold(n_splits=n_cv_folds).split(tr_idx0, groups=tg_row0)]

    tr_tg0 = split_tr_sets[0]
    tr_rnd_idx0 = np.flatnonzero([tg in tr_tg0 for tg in round_tg])
    tg_rnd0 = np.array([f"{round_tg[i][0]}_{round_tg[i][1]}" for i in tr_rnd_idx0])
    folds_rnd = [(tr_rnd_idx0[tr], tr_rnd_idx0[va]) for tr, va in GroupKFold(n_splits=n_cv_folds).split(tr_rnd_idx0, groups=tg_rnd0)]
    X_rich_seq_raw = np.where(seq_mask[..., None], X_rich[safe_idx], 0.0).astype(np.float32)

    with Parallel(n_jobs=N_JOBS) as parallel:
        t_lin0 = time.perf_counter()
        alphas = [100.0, 10000.0] if smoke else [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
        lin_res = parallel(
            delayed(cv_linear_fold)(a, f_i, tr_i, va_i, X_rich, med_all, iqr_all, y_cep_all, y_ae_all, eval_mask)
            for a in alphas for f_i, (tr_i, va_i) in enumerate(folds_row)
        )
        lin_rows = []
        for a in alphas:
            ac = np.concatenate([r[2] for r in lin_res if r[0] == a])
            aa = np.concatenate([r[3] for r in lin_res if r[0] == a])
            c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
            lin_rows.append({"alpha": a, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        lin_cv_df = pd.DataFrame(lin_rows)
        best_lin_cep_alpha = float(lin_cv_df.loc[lin_cv_df["cep_cv"].idxmin(), "alpha"])
        best_lin_ae_alpha = float(lin_cv_df.loc[lin_cv_df["ae_cv"].idxmin(), "alpha"])
        dt_lin = time.perf_counter() - t_lin0

        t_gbt0 = time.perf_counter()
        gbt_depths = (2, 4) if smoke else (2, 4, 6, 8)
        gbt_l2s = (0.0, 1.0) if smoke else (0.0, 0.1, 1.0, 10.0)
        gbt_max_iter = 20 if smoke else 150
        gbt_s1_cfgs = [
            {"max_depth": d, "l2_regularization": l2, "learning_rate": 0.05, "max_iter": gbt_max_iter}
            for d in gbt_depths
            for l2 in gbt_l2s
        ]
        gbt_s1_res = parallel(
            delayed(cv_gbt_fold)(c_i, cfg, f_i, tr_i, va_i, X_rich, med_all, iqr_all, y_cep_all, y_ae_all, eval_mask)
            for c_i, cfg in enumerate(gbt_s1_cfgs) for f_i, (tr_i, va_i) in enumerate(folds_row)
        )
        gbt_s1_rows = []
        for c_i, cfg in enumerate(gbt_s1_cfgs):
            ac = np.concatenate([r[2] for r in gbt_s1_res if r[0] == c_i])
            aa = np.concatenate([r[3] for r in gbt_s1_res if r[0] == c_i])
            c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
            gbt_s1_rows.append({**cfg, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        gbt_s1_df = pd.DataFrame(gbt_s1_rows)

        cep_s1 = gbt_s1_df.loc[gbt_s1_df["cep_cv"].idxmin()]
        ae_s1 = gbt_s1_df.loc[gbt_s1_df["ae_cv"].idxmin()]
        cep_dl2 = (int(cep_s1["max_depth"]), float(cep_s1["l2_regularization"]))
        ae_dl2 = (int(ae_s1["max_depth"]), float(ae_s1["l2_regularization"]))

        s2_pairs = []
        lr_s2_grid = (0.1,) if smoke else (0.02, 0.1)
        for dl2 in sorted({cep_dl2, ae_dl2}):
            for lr_v in lr_s2_grid:
                s2_pairs.append((dl2, lr_v, {"max_depth": dl2[0], "l2_regularization": dl2[1], "learning_rate": lr_v, "max_iter": gbt_max_iter}))
        gbt_s2_res = parallel(
            delayed(cv_gbt_fold)(i, cfg, f_i, tr_i, va_i, X_rich, med_all, iqr_all, y_cep_all, y_ae_all, eval_mask)
            for i, (_, _, cfg) in enumerate(s2_pairs) for f_i, (tr_i, va_i) in enumerate(folds_row)
        )
        gbt_s2_rows = []
        for i, (_, _, cfg) in enumerate(s2_pairs):
            ac = np.concatenate([r[2] for r in gbt_s2_res if r[0] == i])
            aa = np.concatenate([r[3] for r in gbt_s2_res if r[0] == i])
            c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
            gbt_s2_rows.append({**cfg, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        gbt_s2_df = pd.concat([
            gbt_s1_df[(gbt_s1_df["max_depth"] == cep_dl2[0]) & (gbt_s1_df["l2_regularization"] == cep_dl2[1])],
            gbt_s1_df[(gbt_s1_df["max_depth"] == ae_dl2[0]) & (gbt_s1_df["l2_regularization"] == ae_dl2[1])],
            pd.DataFrame(gbt_s2_rows),
        ], ignore_index=True).drop_duplicates(subset=["max_depth", "l2_regularization", "learning_rate"])

        best_cep_lr_row = gbt_s2_df[(gbt_s2_df["max_depth"] == cep_dl2[0]) & (gbt_s2_df["l2_regularization"] == cep_dl2[1])].sort_values("cep_cv").iloc[0]
        best_ae_lr_row = gbt_s2_df[(gbt_s2_df["max_depth"] == ae_dl2[0]) & (gbt_s2_df["l2_regularization"] == ae_dl2[1])].sort_values("ae_cv").iloc[0]
        best_gbt_cep_cfg = {"max_depth": cep_dl2[0], "l2_regularization": cep_dl2[1], "learning_rate": float(best_cep_lr_row["learning_rate"]), "max_iter": gbt_max_iter}
        best_gbt_ae_cfg = {"max_depth": ae_dl2[0], "l2_regularization": ae_dl2[1], "learning_rate": float(best_ae_lr_row["learning_rate"]), "max_iter": gbt_max_iter}
        dt_gbt = time.perf_counter() - t_gbt0

        t_gru0 = time.perf_counter()
        gru_ckpts = (2, 4) if smoke else (20, 40, 60, 90)
        h_grid = (16, 32) if smoke else (16, 32, 64)
        wd_grid = (1e-2, 1e-1) if smoke else (0.0, 1e-3, 1e-2, 1e-1)
        lr_grid = (3e-3, 1e-2) if smoke else (1e-3, 3e-3, 1e-2, 3e-2)
        drop_grid = (0.1, 0.2) if smoke else (0.0, 0.1, 0.2, 0.3, 0.4)
        gru_s1_res = parallel(
            delayed(cv_gru_fold)(
                h_i, h_v, 1e-2, 1e-2, 0.2, gru_ckpts, f_i, tr_i, va_i,
                X_rich_seq_raw, seq_mask, eval_seq, med_seq, iqr_seq, y_cep_seq, y_ae_seq,
            )
            for h_i, h_v in enumerate(h_grid) for f_i, (tr_i, va_i) in enumerate(folds_rnd)
        )
        gru_s1_rows = []
        for h_i, h_v in enumerate(h_grid):
            f_outs = [r[2] for r in gru_s1_res if r[0] == h_i]
            for ep in gru_ckpts:
                ac = np.concatenate([d[ep][0] for d in f_outs])
                aa = np.concatenate([d[ep][1] for d in f_outs])
                c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
                gru_s1_rows.append({"hidden_dim": h_v, "epochs": ep, "lr": 1e-2, "weight_decay": 1e-2, "dropout": 0.2, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        gru_s1_df = pd.DataFrame(gru_s1_rows)
        b_s1 = gru_s1_df.loc[gru_s1_df["sum_cv"].idxmin()]
        bh, bep = int(b_s1["hidden_dim"]), int(b_s1["epochs"])

        extra_wds = [w for w in wd_grid if w != 1e-2]
        wd_res = parallel(
            delayed(cv_gru_fold)(
                i, bh, 1e-2, wd_v, 0.2, (bep,), f_i, tr_i, va_i,
                X_rich_seq_raw, seq_mask, eval_seq, med_seq, iqr_seq, y_cep_seq, y_ae_seq,
            )
            for i, wd_v in enumerate(extra_wds) for f_i, (tr_i, va_i) in enumerate(folds_rnd)
        )
        wd_rows = []
        for wd_v in wd_grid:
            if wd_v == 1e-2:
                wd_rows.append({"weight_decay": wd_v, "cep_cv": float(b_s1["cep_cv"]), "ae_cv": float(b_s1["ae_cv"]), "sum_cv": float(b_s1["sum_cv"])})
            else:
                idx_w = extra_wds.index(wd_v)
                ac = np.concatenate([r[2][bep][0] for r in wd_res if r[0] == idx_w])
                aa = np.concatenate([r[2][bep][1] for r in wd_res if r[0] == idx_w])
                c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
                wd_rows.append({"weight_decay": wd_v, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        wd_sweep_df = pd.DataFrame(wd_rows)
        bwd = float(wd_sweep_df.loc[wd_sweep_df["sum_cv"].idxmin(), "weight_decay"])

        extra_lrs = [x for x in lr_grid if x != 1e-2]
        lr_res = parallel(
            delayed(cv_gru_fold)(
                i, bh, lr_v, bwd, 0.2, (bep,), f_i, tr_i, va_i,
                X_rich_seq_raw, seq_mask, eval_seq, med_seq, iqr_seq, y_cep_seq, y_ae_seq,
            )
            for i, lr_v in enumerate(extra_lrs) for f_i, (tr_i, va_i) in enumerate(folds_rnd)
        )
        lr_rows = []
        for lr_v in lr_grid:
            if lr_v == 1e-2:
                sub = wd_sweep_df[wd_sweep_df["weight_decay"] == bwd].iloc[0]
                lr_rows.append({"lr": lr_v, "cep_cv": float(sub["cep_cv"]), "ae_cv": float(sub["ae_cv"]), "sum_cv": float(sub["sum_cv"])})
            else:
                idx_l = extra_lrs.index(lr_v)
                ac = np.concatenate([r[2][bep][0] for r in lr_res if r[0] == idx_l])
                aa = np.concatenate([r[2][bep][1] for r in lr_res if r[0] == idx_l])
                c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
                lr_rows.append({"lr": lr_v, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        lr_sweep_df = pd.DataFrame(lr_rows)
        blr = float(lr_sweep_df.loc[lr_sweep_df["sum_cv"].idxmin(), "lr"])

        extra_drops = [d for d in drop_grid if d != 0.2]
        drop_res = parallel(
            delayed(cv_gru_fold)(
                i, bh, blr, bwd, d_v, (bep,), f_i, tr_i, va_i,
                X_rich_seq_raw, seq_mask, eval_seq, med_seq, iqr_seq, y_cep_seq, y_ae_seq,
            )
            for i, d_v in enumerate(extra_drops) for f_i, (tr_i, va_i) in enumerate(folds_rnd)
        )
        drop_rows = []
        for d_v in drop_grid:
            if d_v == 0.2:
                sub = lr_sweep_df[lr_sweep_df["lr"] == blr].iloc[0]
                drop_rows.append({"dropout": d_v, "cep_cv": float(sub["cep_cv"]), "ae_cv": float(sub["ae_cv"]), "sum_cv": float(sub["sum_cv"])})
            else:
                idx_d = extra_drops.index(d_v)
                ac = np.concatenate([r[2][bep][0] for r in drop_res if r[0] == idx_d])
                aa = np.concatenate([r[2][bep][1] for r in drop_res if r[0] == idx_d])
                c_m, a_m = np.median(ac) * 100.0, np.median(aa) * 100.0
                drop_rows.append({"dropout": d_v, "cep_cv": c_m, "ae_cv": a_m, "sum_cv": c_m + a_m})
        drop_sweep_df = pd.DataFrame(drop_rows)
        bdrop = float(drop_sweep_df.loc[drop_sweep_df["sum_cv"].idxmin(), "dropout"])
        dt_gru = time.perf_counter() - t_gru0

    best_gru_cfg = {"hidden_dim": bh, "epochs": bep, "lr": blr, "weight_decay": bwd, "dropout": bdrop}
    cv_summary = {
        "cv_timings_sec": {"ridge": round(dt_lin, 2), "gbt": round(dt_gbt, 2), "gru": round(dt_gru, 2)},
        "ridge_alphas": {"cep": best_lin_cep_alpha, "ae": best_lin_ae_alpha},
        "gbt_cep": best_gbt_cep_cfg,
        "gbt_ae": best_gbt_ae_cfg,
        "gru": best_gru_cfg,
    }
    (res_dir / "cv_selected_params.json").write_text(json.dumps(cv_summary, indent=2) + "\n", encoding="utf-8")
    print(f"CV done -> Ridge: {dt_lin:.2f}s | GBT: {dt_gbt:.2f}s | GRU: {dt_gru:.2f}s | best_gru={best_gru_cfg}")

    # Figure 0: CV sensitivity
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    piv = gbt_s1_df.pivot(index="max_depth", columns="l2_regularization", values="sum_cv")
    piv_vals = piv.to_numpy()
    piv_mid = 0.5 * (float(np.nanmin(piv_vals)) + float(np.nanmax(piv_vals)))
    im = axes[0, 0].imshow(piv_vals, cmap="viridis_r", aspect="auto")
    axes[0, 0].set_xticks(range(len(piv.columns)), [str(c) for c in piv.columns])
    axes[0, 0].set_yticks(range(len(piv.index)), [str(i) for i in piv.index])
    axes[0, 0].set_xlabel("l2_regularization")
    axes[0, 0].set_ylabel("max_depth")
    axes[0, 0].set_title("GBT Stage-1 CV Combined (CEP + AE %) at lr=0.05")
    for r_i in range(len(piv.index)):
        for c_i in range(len(piv.columns)):
            v_cell = float(piv.iloc[r_i, c_i])
            axes[0, 0].text(c_i, r_i, f"{v_cell:.2f}", ha="center", va="center", color=("white" if v_cell > piv_mid else "black"), fontsize=9)
    fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04)

    for h_v, col in zip(h_grid, ["#0072B2", "#E69F00", "#CC79A7"]):
        sub_h = gru_s1_df[gru_s1_df["hidden_dim"] == h_v].sort_values("epochs")
        axes[0, 1].plot(sub_h["epochs"], sub_h["cep_cv"], marker="o", color=col, linestyle="-", label=f"h={h_v} CEP")
        axes[0, 1].plot(sub_h["epochs"], sub_h["ae_cv"], marker="s", color=col, linestyle="--", alpha=0.85, label=f"h={h_v} AE")
    axes[0, 1].set_title("GRU Stage-1 CV Learning Curves on Rich 70 (lr=1e-2, wd=1e-2, d=0.2)")
    axes[0, 1].set_xlabel("Epochs")
    axes[0, 1].set_ylabel("5-Fold GroupKFold Median APE (%)")
    axes[0, 1].legend(fontsize=8, ncol=3)
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].semilogx(lin_cv_df["alpha"], lin_cv_df["cep_cv"], marker="o", color="#0072B2", label="Ridge CEP")
    axes[1, 0].semilogx(lin_cv_df["alpha"], lin_cv_df["ae_cv"], marker="s", color="#D55E00", label="Ridge AE")
    axes[1, 0].set_title("Linear-Ridge Regularization Curve (alpha, Rich 70)")
    axes[1, 0].set_xlabel("L2 penalty alpha (log scale)")
    axes[1, 0].set_ylabel("5-Fold GroupKFold Median APE (%)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(range(len(wd_sweep_df)), wd_sweep_df["sum_cv"], marker="o", color="#0072B2", label=f"wd {list(wd_sweep_df['weight_decay'])}")
    axes[1, 1].plot(range(len(lr_sweep_df)), lr_sweep_df["sum_cv"], marker="s", color="#E69F00", label=f"lr {list(lr_sweep_df['lr'])}")
    axes[1, 1].plot(range(len(drop_sweep_df)), drop_sweep_df["sum_cv"], marker="^", color="#CC79A7", label=f"dropout {list(drop_sweep_df['dropout'])}")
    axes[1, 1].set_title(f"GRU Stage-2 Coordinate Sweeps (h={bh}, ep={bep})")
    axes[1, 1].set_xlabel("Coordinate Grid Step Index (0 .. k)")
    axes[1, 1].set_ylabel("Combined CV Median APE (CEP + AE %)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "fig0_cv_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- 2. 50-split Evaluation across all 7 models ---
    summary_cep, summary_ae = {}, {}
    split0_ape_cep, split0_ape_ae = {}, {}
    split_med_cep, split_med_ae = {}, {}
    game_ape_cep, game_ape_ae = {}, {}
    split0_store, split0_gbt_models = {}, None

    def record_model_results(name: str, eval_rows_out):
        """Store bucket, split and game errors of one model."""
        rds_l, nds_l, ac_l, aa_l = [], [], [], []
        sp_c = np.zeros(len(splits), dtype=float)
        sp_a = np.zeros(len(splits), dtype=float)
        g_c_lists = {g: [] for g in range(n_games)}
        g_a_lists = {g: [] for g in range(n_games)}

        for s_idx, gids_s, rds_s, nds_s, ac_s, aa_s in eval_rows_out:
            rds_l.append(rds_s)
            nds_l.append(nds_s)
            ac_l.append(ac_s)
            aa_l.append(aa_s)
            sp_c[s_idx] = float(np.median(ac_s) * 100.0)
            sp_a[s_idx] = float(np.median(aa_s) * 100.0)
            for gid in np.unique(gids_s):
                m = gids_s == gid
                g_c_lists[int(gid)].append(float(np.median(ac_s[m]) * 100.0))
                g_a_lists[int(gid)].append(float(np.median(aa_s[m]) * 100.0))

        rds, nds = np.concatenate(rds_l), np.concatenate(nds_l)
        apes_c, apes_a = np.concatenate(ac_l), np.concatenate(aa_l)

        summary_cep[name] = summarize_buckets(rds, nds, apes_c)
        summary_ae[name] = summarize_buckets(rds, nds, apes_a)
        split0_ape_cep[name] = sp_c[0]
        split0_ape_ae[name] = sp_a[0]
        split_med_cep[name] = sp_c
        split_med_ae[name] = sp_a
        if not smoke:
            assert all(len(v) > 0 for v in g_c_lists.values()), f"Missing OOS game in {name}"
        present_gids = range(n_games) if not smoke else [g for g in range(n_games) if len(g_c_lists[g]) > 0]
        game_ape_cep[name] = np.array([float(np.mean(g_c_lists[g])) for g in present_gids])
        game_ape_ae[name] = np.array([float(np.mean(g_a_lists[g])) for g in present_gids])
        print(f"{name:29s} | CEP: {summary_cep[name]['Overall']:5.2f}% (S0: {sp_c[0]:5.2f}%) | AE: {summary_ae[name]['Overall']:5.2f}% (S0: {sp_a[0]:5.2f}%)", flush=True)

    tabular_specs = [
        ("Linear-Ridge (Rich 70, Tuned)", X_rich, fit_linear_split, {"alpha_cep": best_lin_cep_alpha, "alpha_ae": best_lin_ae_alpha}, False, False),
        ("GBT (Paper Baseline, 31)", X_base, fit_gbt_split, {}, True, False),
        ("GBT (Canonical Only, 22)", X_canon, fit_gbt_split, {}, False, False),
        ("GBT (Separate: Wait+Exec, 48)", X_sep, fit_gbt_split, {"cep_params": best_gbt_cep_cfg, "ae_params": best_gbt_ae_cfg}, False, False),
        ("GBT (Rich 70, Tuned)", X_rich, fit_gbt_split, {"cep_params": best_gbt_cep_cfg, "ae_params": best_gbt_ae_cfg}, True, True),
    ]

    with Parallel(n_jobs=N_JOBS, return_as="generator") as parallel:
        for name, X_mat, worker_fn, extra_kw, store_p0, store_m0 in tabular_specs:
            eval_rows_out = []
            tasks = (
                delayed(worker_fn)(
                    s_idx, tr_m, te_m, X_mat, med_all, iqr_all, y_cep_all, y_ae_all,
                    eval_mask, rd_arr, nd_arr,
                    **extra_kw,
                    keep_preds=(s_idx == 0 and store_p0),
                    **({"keep_models": (s_idx == 0 and store_m0)} if worker_fn is fit_gbt_split else {}),
                )
                for s_idx, (tr_m, te_m) in enumerate(splits)
            )
            for s_idx, rds_s, nds_s, ac_s, aa_s, preds_s, models_s in parallel(tasks):
                gids_s = game_id_arr[splits[s_idx][1] & eval_mask]
                eval_rows_out.append((s_idx, gids_s, rds_s, nds_s, ac_s, aa_s))
                if preds_s is not None:
                    split0_store[name] = preds_s
                if models_s is not None:
                    split0_gbt_models = models_s
            record_model_results(name, eval_rows_out)

        for name, X_flat in [("GRU (Canonical Only, 22, Tuned)", X_canon), ("GRU (Rich 70, Tuned)", X_rich)]:
            X_seq_raw = np.where(seq_mask[..., None], X_flat[safe_idx], 0.0).astype(np.float32)
            eval_rows_out = []
            tasks = (
                delayed(fit_gru_split)(
                    s_idx, tr_tg_set, round_tg, X_seq_raw, seq_mask, eval_seq, seq_orig_idx,
                    med_seq, iqr_seq, y_cep_seq, y_ae_seq, rd_seq, nd_seq,
                    seed=0, keep_preds=(s_idx == 0 and "Rich 70" in name),
                    **best_gru_cfg,
                )
                for s_idx, tr_tg_set in enumerate(split_tr_sets)
            )
            for s_idx, rds_s, nds_s, ac_s, aa_s, preds_s in parallel(tasks):
                tr_tg = split_tr_sets[s_idx]
                te_r = ~np.fromiter((tg in tr_tg for tg in round_tg), dtype=bool, count=len(round_tg))
                gids_s = gid_seq[te_r][eval_seq[te_r]]
                eval_rows_out.append((s_idx, gids_s, rds_s, nds_s, ac_s, aa_s))
                if preds_s is not None:
                    split0_store[name] = preds_s
            record_model_results(name, eval_rows_out)

    # --- 3. Save summary tables and statistical significance tests ---
    cep_df = pd.DataFrame(summary_cep).T.round(2)
    cep_df["Δ vs Paper GBT"] = (cep_df["Overall"] - cep_df.loc["GBT (Paper Baseline, 31)", "Overall"]).round(2)
    cep_df["Δ vs Canon GBT"] = (cep_df["Overall"] - cep_df.loc["GBT (Canonical Only, 22)", "Overall"]).round(2)
    cep_df["Split-0 Held-Out"] = [round(split0_ape_cep[m], 2) for m in cep_df.index]
    cep_df.index.name = "Model"
    cep_df.to_csv(res_dir / "models_cep.csv")

    ae_df = pd.DataFrame(summary_ae).T.round(2)
    ae_df["Δ vs Paper GBT"] = (ae_df["Overall"] - ae_df.loc["GBT (Paper Baseline, 31)", "Overall"]).round(2)
    ae_df["Δ vs Canon GBT"] = (ae_df["Overall"] - ae_df.loc["GBT (Canonical Only, 22)", "Overall"]).round(2)
    ae_df["Split-0 Held-Out"] = [round(split0_ape_ae[m], 2) for m in ae_df.index]
    ae_df.index.name = "Model"
    ae_df.to_csv(res_dir / "models_ae.csv")

    contrasts = [
        ("GBT (Rich 70, Tuned)", "GBT (Paper Baseline, 31)"),
        ("GBT (Rich 70, Tuned)", "GBT (Canonical Only, 22)"),
        ("GBT (Separate: Wait+Exec, 48)", "GBT (Canonical Only, 22)"),
        ("GRU (Rich 70, Tuned)", "GRU (Canonical Only, 22, Tuned)"),
        ("GRU (Rich 70, Tuned)", "GBT (Paper Baseline, 31)"),
        ("GRU (Rich 70, Tuned)", "GBT (Canonical Only, 22)"),
        ("GBT (Rich 70, Tuned)", "GRU (Rich 70, Tuned)"),
    ]
    sig_cep_df = run_paired_tests(contrasts, game_ape_cep, split_med_cep, n_boot=(200 if smoke else 2000))
    sig_ae_df = run_paired_tests(contrasts, game_ape_ae, split_med_ae, n_boot=(200 if smoke else 2000))
    sig_cep_df.to_csv(res_dir / "significance_cep.csv", index=False)
    sig_ae_df.to_csv(res_dir / "significance_ae.csv", index=False)

    # --- 4. Figures 1, 2, 3 ---
    bar_colors = ["#2B2B2B", "#0072B2", "#56B4E9", "#888888", "#E69F00", "#CC79A7", "#D55E00"]
    bucket_cols = ["Overall", "R1, 0 deals", "R1, >=1 deals", "R2-4, 0 deals", "R2-4, >=1 deals"]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    cep_df[bucket_cols].T.plot(kind="bar", ax=axes[0], width=0.84, color=bar_colors)
    axes[0].set_title("CE Price Median APE (%) — 50 Splits (Teammate 70-Col Schema)")
    axes[0].set_ylabel("Median APE (%)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.3)

    ae_df[bucket_cols].T.plot(kind="bar", ax=axes[1], width=0.84, color=bar_colors)
    axes[1].set_title("Allocative Efficiency Median APE (%) — 50 Splits (Teammate 70-Col Schema)")
    axes[1].set_ylabel("Median APE (%)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "fig1_bucketed_ape.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    block_colors = {"Waiting": "#0072B2", "Executed": "#D55E00", "Canonical": "#56B4E9", "Presence Flags": "#E69F00"}
    est_cep0, est_ae0, m_te0 = split0_gbt_models
    y_te0_cep_norm = (y_cep_all[m_te0] - med_all[m_te0]) / iqr_all[m_te0]
    n_perm_repeats = 2 if smoke else 5
    imp_cep = permutation_importance(est_cep0, X_rich[m_te0], y_te0_cep_norm, scoring="neg_mean_absolute_error", n_repeats=n_perm_repeats, random_state=0).importances_mean
    imp_ae = permutation_importance(est_ae0, X_rich[m_te0], y_ae_all[m_te0], scoring="neg_mean_absolute_error", n_repeats=n_perm_repeats, random_state=0).importances_mean

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, imps, title in [
        (axes[0], imp_cep, "Top-15 Features: CE Price (Tuned GBT Rich 70, Split 0)"),
        (axes[1], imp_ae, "Top-15 Features: Allocative Efficiency (Tuned GBT Rich 70, Split 0)"),
    ]:
        top_idx = np.argsort(imps)[-15:]
        names = [RICH_COLUMNS[i] for i in top_idx]
        vals = imps[top_idx]
        cols = [block_colors[block_of(n)] for n in names]
        ax.barh(names, vals, color=cols)
        ax.set_title(title)
        ax.set_xlabel("Mean MAE Increase on Permutation")
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in block_colors.values()]
    fig.legend(handles, block_colors.keys(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout()
    plt.savefig(res_dir / "fig2_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    te0_df = df.loc[m_te0].copy()
    cand = (
        te0_df[te0_df["round"] >= 2]
        .groupby(["treatment", "game", "round"])
        .agg(n_snaps=("time", "count"), max_deals=("n_unique_deals_round", "max"))
        .reset_index()
    )
    pick = cand.sort_values(["max_deals", "n_snaps"], ascending=False).iloc[0]
    sub0 = te0_df[(te0_df["treatment"] == pick["treatment"]) & (te0_df["game"] == pick["game"]) & (te0_df["round"] == pick["round"])].sort_values("time")
    sub0_idx = sub0.index.to_numpy()
    w_bid0 = np.where(flg_s[sub0_idx, 0] > 0, wait_s[sub0_idx, 10], np.nan)
    w_ask0 = np.where(flg_s[sub0_idx, 1] > 0, wait_s[sub0_idx, 11], np.nan)

    traj_models = ["GBT (Paper Baseline, 31)", "GBT (Rich 70, Tuned)", "GRU (Rich 70, Tuned)"]
    traj_styles = [("#0072B2", "-.", 1.9), ("#E69F00", "-", 2.2), ("#CC79A7", ":", 2.2)]
    pred_maps = {m: {int(i): (float(c), float(a)) for i, c, a in zip(*split0_store[m])} for m in traj_models}

    t_axis = sub0["time"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    axes[0].fill_between(t_axis, w_bid0, w_ask0, color="#D9D9D9", alpha=0.55, label="Waiting Bid–Ask Spread")
    axes[0].axhline(sub0["ce_round"].iloc[0], color="black", linestyle="--", linewidth=1.4, label="True CE Price")
    deal_mask = sub0["n_unique_deals_round"].diff().fillna(sub0["n_unique_deals_round"]) > 0
    axes[0].scatter(t_axis[deal_mask], sub0.loc[deal_mask, "realized_price"], color="#D55E00", edgecolor="black", linewidth=0.7, marker="D", zorder=5, s=42, label="Executed Trades")
    axes[1].axhline(sub0["allocative_efficiency_round"].iloc[0], color="black", linestyle="--", linewidth=1.4, label="True Round AE")

    ae_vals = [float(sub0["allocative_efficiency_round"].iloc[0])]
    for m_name, (col, ls, lw) in zip(traj_models, traj_styles):
        pc = [pred_maps[m_name][int(idx)][0] for idx in sub0.index]
        pa = [pred_maps[m_name][int(idx)][1] for idx in sub0.index]
        ae_vals.extend(pa)
        axes[0].plot(t_axis, pc, label=m_name, color=col, linestyle=ls, linewidth=lw)
        axes[1].plot(t_axis, pa, label=m_name, color=col, linestyle=ls, linewidth=lw)

    axes[0].set_title(f"Within-Round Trajectory — {pick['treatment']} Game {int(pick['game'])}, Round {int(pick['round'])}")
    axes[0].set_ylabel("Price")
    axes[0].legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)
    axes[0].grid(alpha=0.3)

    ae_lo, ae_hi = min(ae_vals), max(ae_vals)
    ae_pad = max(0.03, 0.25 * (ae_hi - ae_lo))
    axes[1].set_ylabel("Allocative Efficiency")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylim(max(0.0, ae_lo - ae_pad), min(1.02, ae_hi + ae_pad))
    axes[1].legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "fig3_trajectory.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- 5. Block importance & 50-split LOBO ablation ---
    block_order = ["Waiting", "Executed", "Presence Flags", "Canonical"]
    new_blocks = ["Waiting", "Executed", "Presence Flags"]
    block_idx = {b: [i for i, col in enumerate(RICH_COLUMNS) if block_of(col) == b] for b in block_order}
    assigned_flat = [i for b in block_order for i in block_idx[b]]
    assert len(assigned_flat) == len(RICH_COLUMNS) and len(set(assigned_flat)) == len(RICH_COLUMNS)

    all_new_idx = sorted(i for b in new_blocks for i in block_idx[b])
    canon_idx = block_idx["Canonical"]

    imp_cep_pos = np.maximum(imp_cep, 0.0)
    imp_ae_pos = np.maximum(imp_ae, 0.0)
    tot_cep_imp = float(imp_cep_pos.sum()) or 1.0
    tot_ae_imp = float(imp_ae_pos.sum()) or 1.0

    X_te0 = X_rich[m_te0]
    y_cep_te0, y_ae_te0 = y_cep_all[m_te0], y_ae_all[m_te0]
    med_te0, iqr_te0 = med_all[m_te0], iqr_all[m_te0]
    base_cep0 = float(np.median(ape_cep(y_cep_te0, est_cep0.predict(X_te0) * iqr_te0 + med_te0)) * 100.0)
    base_ae0 = float(np.median(ape_ae(y_ae_te0, np.clip(est_ae0.predict(X_te0), 0.0, 1.0))) * 100.0)

    rng = np.random.default_rng(0)
    perm_groups = [(b, block_idx[b]) for b in block_order] + [("All New Blocks", all_new_idx)]
    perm_rows = []
    n_grp_perm = 2 if smoke else 10
    for g_name, col_idxs in perm_groups:
        d_cep_l, d_ae_l = [], []
        X_perm = X_te0.copy()
        for _ in range(n_grp_perm):
            perm = rng.permutation(len(X_te0))
            X_perm[:, col_idxs] = X_te0[perm][:, col_idxs]
            p_cep = est_cep0.predict(X_perm) * iqr_te0 + med_te0
            p_ae = np.clip(est_ae0.predict(X_perm), 0.0, 1.0)
            d_cep_l.append(float(np.median(ape_cep(y_cep_te0, p_cep)) * 100.0) - base_cep0)
            d_ae_l.append(float(np.median(ape_ae(y_ae_te0, p_ae)) * 100.0) - base_ae0)
            X_perm[:, col_idxs] = X_te0[:, col_idxs]

        perm_rows.append({
            "Block": g_name,
            "Features": len(col_idxs),
            "Single-Perm CEP Share (%)": float(imp_cep_pos[col_idxs].sum()) / tot_cep_imp * 100.0,
            "Single-Perm AE Share (%)": float(imp_ae_pos[col_idxs].sum()) / tot_ae_imp * 100.0,
            "Group-Perm Δ CEP (pp)": float(np.mean(d_cep_l)),
            "Group-Perm CEP Std": float(np.std(d_cep_l)),
            "Group-Perm Δ AE (pp)": float(np.mean(d_ae_l)),
            "Group-Perm AE Std": float(np.std(d_ae_l)),
        })
    block_perm_df = pd.DataFrame(perm_rows).set_index("Block").round(2)
    block_perm_df.to_csv(res_dir / "block_importance.csv")

    full_cep_overall = float(cep_df.loc["GBT (Rich 70, Tuned)", "Overall"])
    full_ae_overall = float(ae_df.loc["GBT (Rich 70, Tuned)", "Overall"])
    ablation_specs = [(b, [i for i in range(X_rich.shape[1]) if i not in set(block_idx[b])]) for b in block_order] + [("All New Blocks", canon_idx)]

    lobo_rows = []
    with Parallel(n_jobs=N_JOBS, return_as="generator") as parallel:
        for b_name, keep_cols in ablation_specs:
            X_sub = X_rich[:, keep_cols]
            ac_l, aa_l = [], []
            tasks = (
                delayed(fit_gbt_split)(
                    s_idx, tr_m, te_m, X_sub, med_all, iqr_all, y_cep_all, y_ae_all,
                    eval_mask, rd_arr, nd_arr,
                    cep_params=best_gbt_cep_cfg, ae_params=best_gbt_ae_cfg,
                )
                for s_idx, (tr_m, te_m) in enumerate(splits)
            )
            for _, _, _, ac_s, aa_s, _, _ in parallel(tasks):
                ac_l.append(ac_s)
                aa_l.append(aa_s)
            c_med = float(np.median(np.concatenate(ac_l)) * 100.0)
            a_med = float(np.median(np.concatenate(aa_l)) * 100.0)
            lobo_rows.append({
                "Dropped Block": b_name,
                "Remaining Feats": len(keep_cols),
                "50-Split CEP (%)": c_med,
                "LOBO Δ CEP (pp)": c_med - full_cep_overall,
                "50-Split AE (%)": a_med,
                "LOBO Δ AE (pp)": a_med - full_ae_overall,
            })
    lobo_df = pd.DataFrame(lobo_rows).set_index("Dropped Block").round(2)
    lobo_df.to_csv(res_dir / "lobo_ablation.csv")

    plot_labels = block_order + ["All New Blocks"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    y_pos = np.arange(len(plot_labels))
    h_bar = 0.36
    for ax, g_col, g_std_col, l_col, title in [
        (axes[0], "Group-Perm Δ CEP (pp)", "Group-Perm CEP Std", "LOBO Δ CEP (pp)", "CE Price: Accuracy Loss When Block Is Shuffled / Dropped"),
        (axes[1], "Group-Perm Δ AE (pp)", "Group-Perm AE Std", "LOBO Δ AE (pp)", "Allocative Efficiency: Accuracy Loss When Block Is Shuffled / Dropped"),
    ]:
        g_vals = [float(block_perm_df.loc[lbl, g_col]) for lbl in plot_labels]
        g_errs = [float(block_perm_df.loc[lbl, g_std_col]) for lbl in plot_labels]
        l_vals = [float(lobo_df.loc[lbl, l_col]) for lbl in plot_labels]
        ax.barh(y_pos + h_bar / 2, g_vals, height=h_bar, xerr=g_errs, capsize=3, color="#0072B2", label="Split-0 Grouped Perm (±1 SD)")
        ax.barh(y_pos - h_bar / 2, l_vals, height=h_bar, color="#E69F00", label="50-Split LOBO Retrain")
        ax.axvline(0.0, color="black", linewidth=0.9)
        ax.set_yticks(y_pos, plot_labels)
        ax.invert_yaxis()
        ax.set_xlabel("Δ Median APE (percentage points; >0 = block helps)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(res_dir / "fig4_block_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"All enriched model evaluations and plots finished in {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
