"""Plot Figure 1 (Section II-A): Paper 3-Tree GBT Collapse to X_median + c_0 * X_iqr.

Reproduces the 50-split out-of-sample mean check from `notebooks/baselines.ipynb` Cell 12
using the cached `ikica_snapshots.ft` dataset and saves `fig_paper_gbt_collapse.png` plus
`paper_gbt_collapse.json` under `enriched/results/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ENRICHED_DIR = Path(__file__).resolve().parent
if str(ENRICHED_DIR) not in sys.path:
    sys.path.insert(0, str(ENRICHED_DIR))

from ml_workers import DYNAMIC_TREATMENTS, ape_cep, make_splits, normalize_rows


def main() -> None:
    """Compare the paper's three-tree GBT with a constant spread rule and plot Figure 1."""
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
    X_gbt_plot = np.hstack([X_q_all, df[dummy_cols + ["n_unique_deals_round", "round"]].to_numpy(dtype=float)])
    y_cep = df["ce_round"].to_numpy(dtype=float)
    ev_mask = (df["round"].to_numpy() < 5) & (df["n_unique_deals_round"].to_numpy() < 6)

    sum_gbt = np.zeros(len(df), dtype=float)
    sum_const = np.zeros(len(df), dtype=float)
    cnt = np.zeros(len(df), dtype=float)
    a_gbt, a_const, a_med = [], [], []
    c0s, split_r2s, split_diffs = [], [], []

    for tr_m, te_m in splits:
        m_te = te_m & ev_mask
        y_tr = (y_cep[tr_m] - med_all[tr_m]) / iqr_all[tr_m]
        c0 = float(np.median(y_tr))
        c0s.append(c0)

        p_gbt = (
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=3,
                max_depth=3,
                learning_rate=0.01,
                early_stopping=False,
                random_state=0,
            )
            .fit(X_gbt_plot[tr_m], y_tr)
            .predict(X_gbt_plot[m_te])
            * iqr_all[m_te]
            + med_all[m_te]
        )
        p_const = med_all[m_te] + c0 * iqr_all[m_te]

        sum_gbt[m_te] += p_gbt
        sum_const[m_te] += p_const
        cnt[m_te] += 1.0

        split_r2s.append(1.0 - float(np.sum((p_gbt - p_const) ** 2) / np.sum((p_gbt - p_gbt.mean()) ** 2)))
        split_diffs.append(float(np.median(np.abs(p_gbt - p_const))))
        a_gbt.append(ape_cep(y_cep[m_te], p_gbt))
        a_const.append(ape_cep(y_cep[m_te], p_const))
        a_med.append(ape_cep(y_cep[m_te], med_all[m_te]))

    ok = cnt > 0
    avg_gbt = sum_gbt[ok] / cnt[ok]
    avg_const = sum_const[ok] / cnt[ok]
    ape_g, ape_c, ape_m = [float(np.median(np.concatenate(a)) * 100.0) for a in (a_gbt, a_const, a_med)]
    c0_mean, c0_std = float(np.mean(c0s)), float(np.std(c0s))
    r2_mean, diff_mean = float(np.mean(split_r2s)), float(np.mean(split_diffs))

    stats = {
        "n_oos_snapshots": int(ok.sum()),
        "c0_mean": round(c0_mean, 4),
        "c0_std": round(c0_std, 4),
        "ape_paper_3tree_pct": round(ape_g, 2),
        "ape_const_rule_pct": round(ape_c, 2),
        "ape_raw_median_pct": round(ape_m, 2),
        "per_split_r2_mean": round(r2_mean, 6),
        "per_split_median_abs_diff": round(diff_mean, 4),
    }
    (res_dir / "paper_gbt_collapse.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
    ax.scatter(
        avg_const,
        avg_gbt,
        s=10,
        color="#0072B2",
        alpha=0.35,
        edgecolors="none",
        rasterized=True,
        label=f"{int(ok.sum()):,} Snapshots (50-Split Mean)",
    )
    lo = float(min(np.quantile(avg_const, 0.002), np.quantile(avg_gbt, 0.002)))
    hi = float(max(np.quantile(avg_const, 0.998), np.quantile(avg_gbt, 0.998)))
    pad = 0.03 * (hi - lo)
    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        color="#D55E00",
        ls="--",
        lw=2.0,
        label=r"Identity ($\hat{p}_{\mathrm{GBT}} = X_{\mathrm{median}} + c_0 \cdot X_{\mathrm{iqr}}$)",
    )
    ax.set(
        xlim=(lo - pad, hi + pad),
        ylim=(lo - pad, hi + pad),
        xlabel=r"Denormalised Constant-Rule CE Price, $X_{\mathrm{median}} + c_0 \cdot X_{\mathrm{iqr}}$",
        ylabel=r"Denormalised Paper 3-Tree GBT CE Price, $\hat{p}_{\mathrm{GBT}}$",
        title="Paper's 3-Tree GBT vs. Constant Rule (50-Split Out-of-Sample Mean)",
    )
    txt = (
        f"50-Split Median APE:\n"
        f"  Paper 3-tree GBT : {ape_g:.2f}%\n"
        f"  Constant c_0 rule : {ape_c:.2f}%\n"
        f"  Raw X_median      : {ape_m:.2f}%\n\n"
        f"c_0 = {c0_mean:.3f} ± {c0_std:.3f}\n"
        f"Per-split R² = {r2_mean:.5f}\n"
        f"Per-split med |diff| = {diff_mean:.2f}"
    )
    ax.text(
        0.04, 0.96, txt,
        transform=ax.transAxes, va="top", ha="left", fontsize=8.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", fc="white", ec="#7F7F7F", alpha=0.94),
    )
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.93)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out_png = res_dir / "fig_paper_gbt_collapse.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} | APE GBT={ape_g:.2f}% Const={ape_c:.2f}% Med={ape_m:.2f}% | R2={r2_mean:.6f}")


if __name__ == "__main__":
    main()
