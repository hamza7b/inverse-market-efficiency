"""Parallel per-split and GroupKFold CV workers for ml.ipynb.

Each worker sets single-thread BLAS/OpenMP/PyTorch limits so `joblib.Parallel`
can run 8 splits or CV folds simultaneously across CPU cores without thread
oversubscription.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from contextlib import nullcontext
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DYNAMIC_TREATMENTS = ("FullSShift", "FullFromBtoS", "FullFromStoB")


def make_splits(data: pd.DataFrame, ratio: float = 0.5, n_samples: int = 50):
    """Build the 50 canonical treatment-stratified 50/50 game-level train/test splits."""
    tg = data[["treatment", "game"]].drop_duplicates().sort_values(["treatment", "game"])
    splits = []
    for s in range(n_samples):
        tr_set = set()
        for t, grp in tg.groupby("treatment", sort=True):
            np.random.seed(s)
            games = grp["game"].to_numpy()
            chosen = np.random.choice(games, size=round(len(games) * ratio + 1e-8), replace=False)
            tr_set.update((t, int(g)) for g in chosen)
        is_tr = np.fromiter(((t, int(g)) in tr_set for t, g in zip(data["treatment"], data["game"])), dtype=bool, count=len(data))
        splits.append((is_tr, ~is_tr))
    return splits


def normalize_rows(X: np.ndarray, q_low: float = 0.35, q_high: float = 0.65):
    """Row-wise normalize quote features by median and inter-quantile spread."""
    med = np.median(X, axis=1)
    iqr = np.quantile(X, q_high, axis=1) - np.quantile(X, q_low, axis=1)
    iqr = np.where(iqr == 0, 1.0, iqr)
    return (X - med[:, None]) / iqr[:, None], med, iqr


def summarize_buckets(rds: np.ndarray, nds: np.ndarray, apes: np.ndarray) -> dict[str, float]:
    """Compute overall and (round, deals)-bucketed Median APE (%) metrics."""
    return {
        "Overall": float(np.median(apes) * 100.0),
        "R1, 0 deals": float(np.median(apes[(rds == 1) & (nds == 0)]) * 100.0),
        "R1, >=1 deals": float(np.median(apes[(rds == 1) & (nds >= 1)]) * 100.0),
        "R2-4, 0 deals": float(np.median(apes[(rds >= 2) & (nds == 0)]) * 100.0),
        "R2-4, >=1 deals": float(np.median(apes[(rds >= 2) & (nds >= 1)]) * 100.0),
    }
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    threadpool_limits = None


def ape_cep(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Absolute percentage error for competitive equilibrium price."""
    return np.abs(y_pred - y_true) / y_true


def ape_ae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Adjusted absolute percentage error for allocative efficiency (handles 0 targets)."""
    denom = np.where(y_true == 0, np.where(y_pred == 0, 1.0, y_pred), y_true)
    return np.abs(y_pred - y_true) / denom


def _single_thread_ctx():
    """Limit numeric libraries to one thread inside a worker."""
    return threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()


def _build_causal_gru(in_dim: int, hidden_dim: int, dropout: float):
    """Build the compact per-round residual Causal GRU model (lazy torch import)."""
    import torch
    import torch.nn as nn

    class CausalMarketGRU(nn.Module):
        """One-layer residual GRU with price and efficiency heads."""
        def __init__(self):
            """Build the layers."""
            super().__init__()
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
            self.out_drop = nn.Dropout(dropout)
            self.cep_head = nn.Linear(hidden_dim, 1)
            self.ae_head = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(self.cep_head.weight)
            nn.init.zeros_(self.cep_head.bias)
            nn.init.zeros_(self.ae_head.weight)
            nn.init.constant_(self.ae_head.bias, 1.7)

        def forward(self, x):
            """Price and efficiency outputs for a batch of rounds."""
            z = self.in_proj(x)
            h, _ = self.gru(z)
            h = self.out_drop(h + z)
            return self.cep_head(h).squeeze(-1), torch.sigmoid(self.ae_head(h).squeeze(-1))

    return CausalMarketGRU()


def _fit_eval_linear(
    X_tr: np.ndarray,
    y_tr_cep: np.ndarray,
    y_tr_ae: np.ndarray,
    X_te: np.ndarray,
    med_te: np.ndarray,
    iqr_te: np.ndarray,
    alpha_cep: float,
    alpha_ae: float,
):
    """Fit Standardized Ridge regression (closed-form L2 least squares) for CEP & AE."""
    est_cep = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha_cep),
    ).fit(X_tr, y_tr_cep)
    est_ae = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha_ae),
    ).fit(X_tr, y_tr_ae)
    pred_cep = est_cep.predict(X_te) * iqr_te + med_te
    pred_ae = np.clip(est_ae.predict(X_te), 0.0, 1.0)
    return pred_cep, pred_ae


def fit_linear_split(
    s_idx: int,
    tr_m: np.ndarray,
    te_m: np.ndarray,
    X_mat: np.ndarray,
    med_all: np.ndarray,
    iqr_all: np.ndarray,
    y_cep_all: np.ndarray,
    y_ae_all: np.ndarray,
    eval_mask: np.ndarray,
    rd_arr: np.ndarray,
    nd_arr: np.ndarray,
    alpha_cep: float = 10.0,
    alpha_ae: float = 10.0,
    keep_preds: bool = False,
):
    """Fit and evaluate Standardized Ridge regression (CEP + AE) on one train/test split."""
    m_te = te_m & eval_mask
    y_tr_cep = (y_cep_all[tr_m] - med_all[tr_m]) / iqr_all[tr_m]
    with _single_thread_ctx():
        pred_cep, pred_ae = _fit_eval_linear(
            X_mat[tr_m], y_tr_cep, y_ae_all[tr_m],
            X_mat[m_te], med_all[m_te], iqr_all[m_te],
            alpha_cep, alpha_ae,
        )
    preds_out = (np.flatnonzero(m_te), pred_cep, pred_ae) if keep_preds else None
    return (
        s_idx,
        rd_arr[m_te],
        nd_arr[m_te],
        ape_cep(y_cep_all[m_te], pred_cep),
        ape_ae(y_ae_all[m_te], pred_ae),
        preds_out,
        None,
    )


def fit_gbt_split(
    s_idx: int,
    tr_m: np.ndarray,
    te_m: np.ndarray,
    X_mat: np.ndarray,
    med_all: np.ndarray,
    iqr_all: np.ndarray,
    y_cep_all: np.ndarray,
    y_ae_all: np.ndarray,
    eval_mask: np.ndarray,
    rd_arr: np.ndarray,
    nd_arr: np.ndarray,
    cep_params: dict | None = None,
    ae_params: dict | None = None,
    keep_preds: bool = False,
    keep_models: bool = False,
):
    """Fit and evaluate L1 HistGradientBoostingRegressor (CEP + AE) on one split."""
    m_te = te_m & eval_mask
    y_tr_cep = (y_cep_all[tr_m] - med_all[tr_m]) / iqr_all[tr_m]

    kw_cep = dict(loss="absolute_error", max_iter=100, max_depth=4, learning_rate=0.05, early_stopping=False, random_state=0)
    kw_ae = dict(loss="absolute_error", max_iter=100, max_depth=5, learning_rate=0.05, early_stopping=False, random_state=0)
    if cep_params:
        kw_cep.update(cep_params)
    if ae_params:
        kw_ae.update(ae_params)

    with _single_thread_ctx():
        est_cep = HistGradientBoostingRegressor(**kw_cep).fit(X_mat[tr_m], y_tr_cep)
        est_ae = HistGradientBoostingRegressor(**kw_ae).fit(X_mat[tr_m], y_ae_all[tr_m])

    pred_cep = est_cep.predict(X_mat[m_te]) * iqr_all[m_te] + med_all[m_te]
    pred_ae = np.clip(est_ae.predict(X_mat[m_te]), 0.0, 1.0)

    preds_out = (np.flatnonzero(m_te), pred_cep, pred_ae) if keep_preds else None
    models_out = (est_cep, est_ae, m_te) if keep_models else None
    return (
        s_idx,
        rd_arr[m_te],
        nd_arr[m_te],
        ape_cep(y_cep_all[m_te], pred_cep),
        ape_ae(y_ae_all[m_te], pred_ae),
        preds_out,
        models_out,
    )


def _train_eval_gru_arrays(
    tr_r: np.ndarray,
    te_r: np.ndarray,
    X_seq_raw: np.ndarray,
    seq_mask: np.ndarray,
    eval_seq: np.ndarray,
    med_seq: np.ndarray,
    iqr_seq: np.ndarray,
    y_cep_seq: np.ndarray,
    y_ae_seq: np.ndarray,
    hidden_dim: int,
    dropout: float,
    ckpts: tuple[int, ...],
    lr: float,
    weight_decay: float,
    seed: int,
):
    """Train CausalMarketGRU up to max(ckpts) and return (preds_at_ckpt, raw_preds_last)."""
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    max_epochs = int(max(ckpts))
    ckpt_set = set(int(c) for c in ckpts)

    with _single_thread_ctx():
        scaler = StandardScaler().fit(X_seq_raw[tr_r][seq_mask[tr_r]])

        def _scale(sel) -> torch.Tensor:
            """Standardise the selected rounds and zero the padding."""
            arr = X_seq_raw[sel].copy()
            m = seq_mask[sel]
            arr[m] = np.clip(scaler.transform(arr[m]), -10.0, 10.0)
            arr[~m] = 0.0
            return torch.from_numpy(arr)

        X_tr_t = _scale(tr_r)
        X_te_t = _scale(te_r)
        m_tr_t = torch.from_numpy(seq_mask[tr_r].astype(np.float32))
        med_tr_t = torch.from_numpy(med_seq[tr_r])
        iqr_tr_t = torch.from_numpy(iqr_seq[tr_r])
        y_cep_tr_t = torch.from_numpy(y_cep_seq[tr_r])
        y_ae_tr_t = torch.from_numpy(y_ae_seq[tr_r])
        ae_denom_t = torch.clamp(y_ae_tr_t, min=0.25)

        torch.manual_seed(seed)
        model = _build_causal_gru(X_seq_raw.shape[-1], hidden_dim, dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
        denom_count = m_tr_t.sum()

        ev = eval_seq[te_r]
        y_cep_ev = y_cep_seq[te_r][ev]
        y_ae_ev = y_ae_seq[te_r][ev]
        ckpt_apes = {}
        last_preds = None

        model.train()
        for ep in range(1, max_epochs + 1):
            opt.zero_grad()
            delta_cep, pred_ae = model(X_tr_t)
            pred_cep = med_tr_t + iqr_tr_t * delta_cep
            loss_cep = (torch.abs(pred_cep - y_cep_tr_t) / y_cep_tr_t * m_tr_t).sum() / denom_count
            loss_ae = (torch.abs(pred_ae - y_ae_tr_t) / ae_denom_t * m_tr_t).sum() / denom_count
            (loss_cep + loss_ae).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if ep in ckpt_set:
                model.eval()
                with torch.no_grad():
                    delta_te, pred_ae_te = model(X_te_t)
                    pred_cep_te = med_seq[te_r] + iqr_seq[te_r] * delta_te.numpy()
                    pred_ae_te = np.clip(pred_ae_te.numpy(), 0.0, 1.0)
                ckpt_apes[ep] = (
                    ape_cep(y_cep_ev, pred_cep_te[ev]),
                    ape_ae(y_ae_ev, pred_ae_te[ev]),
                )
                last_preds = (pred_cep_te[ev], pred_ae_te[ev])
                model.train()

    return ckpt_apes, last_preds


def fit_gru_split(
    s_idx: int,
    tr_tg_set: set[tuple[str, int]],
    round_tg: list[tuple[str, int]],
    X_seq_raw: np.ndarray,
    seq_mask: np.ndarray,
    eval_seq: np.ndarray,
    seq_orig_idx: np.ndarray,
    med_seq: np.ndarray,
    iqr_seq: np.ndarray,
    y_cep_seq: np.ndarray,
    y_ae_seq: np.ndarray,
    rd_seq: np.ndarray,
    nd_seq: np.ndarray,
    hidden_dim: int = 16,
    dropout: float = 0.2,
    epochs: int = 20,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 0,
    keep_preds: bool = False,
):
    """Fit and evaluate the compact per-round residual Causal GRU on one split."""
    tr_r = np.fromiter((tg in tr_tg_set for tg in round_tg), dtype=bool, count=len(round_tg))
    te_r = ~tr_r
    ckpt_apes, last_preds = _train_eval_gru_arrays(
        tr_r, te_r, X_seq_raw, seq_mask, eval_seq,
        med_seq, iqr_seq, y_cep_seq, y_ae_seq,
        hidden_dim=hidden_dim, dropout=dropout, ckpts=(epochs,),
        lr=lr, weight_decay=weight_decay, seed=seed + s_idx,
    )
    ev = eval_seq[te_r]
    ac, aa = ckpt_apes[epochs]
    preds_out = (seq_orig_idx[te_r][ev], last_preds[0], last_preds[1]) if keep_preds else None
    return (
        s_idx,
        rd_seq[te_r][ev],
        nd_seq[te_r][ev],
        ac,
        aa,
        preds_out,
    )


def cv_linear_fold(
    alpha: float,
    f_idx: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    X_mat: np.ndarray,
    med_all: np.ndarray,
    iqr_all: np.ndarray,
    y_cep_all: np.ndarray,
    y_ae_all: np.ndarray,
    eval_mask: np.ndarray,
):
    """Run one GroupKFold validation fold for Ridge regression at regularization alpha."""
    va_eval = va_idx[eval_mask[va_idx]]
    y_tr_cep = (y_cep_all[tr_idx] - med_all[tr_idx]) / iqr_all[tr_idx]
    with _single_thread_ctx():
        pred_cep, pred_ae = _fit_eval_linear(
            X_mat[tr_idx], y_tr_cep, y_ae_all[tr_idx],
            X_mat[va_eval], med_all[va_eval], iqr_all[va_eval],
            alpha, alpha,
        )
    return alpha, f_idx, ape_cep(y_cep_all[va_eval], pred_cep), ape_ae(y_ae_all[va_eval], pred_ae)


def cv_gbt_fold(
    cfg_idx: int,
    cfg: dict,
    f_idx: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    X_mat: np.ndarray,
    med_all: np.ndarray,
    iqr_all: np.ndarray,
    y_cep_all: np.ndarray,
    y_ae_all: np.ndarray,
    eval_mask: np.ndarray,
):
    """Run one GroupKFold validation fold for L1 HistGradientBoostingRegressor."""
    va_eval = va_idx[eval_mask[va_idx]]
    y_tr_cep = (y_cep_all[tr_idx] - med_all[tr_idx]) / iqr_all[tr_idx]
    kw = dict(loss="absolute_error", early_stopping=False, random_state=0, **cfg)
    with _single_thread_ctx():
        est_cep = HistGradientBoostingRegressor(**kw).fit(X_mat[tr_idx], y_tr_cep)
        est_ae = HistGradientBoostingRegressor(**kw).fit(X_mat[tr_idx], y_ae_all[tr_idx])
    pred_cep = est_cep.predict(X_mat[va_eval]) * iqr_all[va_eval] + med_all[va_eval]
    pred_ae = np.clip(est_ae.predict(X_mat[va_eval]), 0.0, 1.0)
    return cfg_idx, f_idx, ape_cep(y_cep_all[va_eval], pred_cep), ape_ae(y_ae_all[va_eval], pred_ae)


def cv_gru_fold(
    cfg_idx: int,
    hidden_dim: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    ckpts: tuple[int, ...],
    f_idx: int,
    tr_r_idx: np.ndarray,
    va_r_idx: np.ndarray,
    X_seq_raw: np.ndarray,
    seq_mask: np.ndarray,
    eval_seq: np.ndarray,
    med_seq: np.ndarray,
    iqr_seq: np.ndarray,
    y_cep_seq: np.ndarray,
    y_ae_seq: np.ndarray,
    seed: int = 0,
):
    """Train CausalMarketGRU on one CV fold up to max(ckpts) and return APEs per checkpoint."""
    ckpt_apes, _ = _train_eval_gru_arrays(
        tr_r_idx, va_r_idx, X_seq_raw, seq_mask, eval_seq,
        med_seq, iqr_seq, y_cep_seq, y_ae_seq,
        hidden_dim=hidden_dim, dropout=dropout, ckpts=ckpts,
        lr=lr, weight_decay=weight_decay, seed=seed + f_idx,
    )
    return cfg_idx, f_idx, ckpt_apes
