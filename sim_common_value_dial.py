"""Sweep the common-value weight dial w in [0, 1) for v_i(w) = V + (1 - w) * u_i^lab.

Run from ML_sim/:
  python sim_common_value_dial.py [n_seeds, default 1]
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sim_eval import MODELS
from sim_market import Config, simulate
from sim_support import BUY_COLS, SELL_COLS, ape, ape_paper, predict, recompute

COMMON_WEIGHTS = [0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.98]
RESULTS_DIR = Path("sim_results")
JSON_PATH = RESULTS_DIR / "common_value_dial.json"
CSV_PATH = RESULTS_DIR / "common_value_dial_summary.csv"
PLOT_PATH = RESULTS_DIR / "common_value_dial.png"


def nanmedian_safe(values: np.ndarray) -> float | None:
    finite_mask = np.isfinite(values)
    return round(float(np.median(values[finite_mask])), 4) if finite_mask.any() else None


def score_common_weight(common_weight: float, seed: int, models: dict) -> dict:
    """Simulate one common-value weight and seed, then score AE and CEP models."""
    config = Config(name=f"dial_{common_weight:.2f}", seed=seed, common_weight=common_weight)
    orders_df, snapshots_df = simulate(config)

    feature_frames = {}
    for feature_kind in ("running", "live"):
        frame = snapshots_df.copy()
        frame[BUY_COLS + SELL_COLS] = recompute(orders_df, frame, feature_kind)
        feature_frames[feature_kind] = frame

    rounds_grouped = snapshots_df.groupby(["treatment", "game", "round"])
    round_efficiency = rounds_grouped["allocative_efficiency_round"].first()
    round_deals = rounds_grouped["n_unique_deals_round"].max()

    live_frame = feature_frames["live"]
    ae_target = live_frame["allocative_efficiency_round"].to_numpy(dtype=float)
    cep_target = live_frame["ce_round"].to_numpy(dtype=float)
    has_deals = live_frame["n_unique_deals_round"].to_numpy(dtype=float) > 0

    running_preds = predict(feature_frames["running"], BUY_COLS + SELL_COLS, models["running"])
    live_preds = predict(live_frame, BUY_COLS + SELL_COLS, models["live"])

    best_bid = live_frame[BUY_COLS[-1]].to_numpy(dtype=float)
    best_ask = live_frame[SELL_COLS[0]].to_numpy(dtype=float)
    book_midpoint = np.where((best_bid > 0) & (best_ask > 0), 0.5 * (best_bid + best_ask), np.nan)
    last_trade_price = np.where(has_deals, live_frame["realized_price"].to_numpy(dtype=float), np.nan)
    cemh_pred = np.where(has_deals, live_preds["cep_cemh"].to_numpy(dtype=float), np.nan)

    ae_gbt_live_pred = live_preds["ae_gbt"].to_numpy(dtype=float)

    return {
        "common_weight": common_weight,
        "seed": seed,
        "true_efficiency_median": round(float(round_efficiency.median()), 4),
        "trades_per_round": round(float(round_deals.median()), 2),
        "zero_trade_rounds_pct": round(100.0 * float((round_deals == 0).mean()), 2),
        "ae_gbt_live": nanmedian_safe(ape_paper(ae_gbt_live_pred, ae_target)),
        "ae_ob_rlm_live": nanmedian_safe(ape_paper(live_preds["ae_ob_rlm"].to_numpy(dtype=float), ae_target)),
        "ae_gbt_running": nanmedian_safe(ape_paper(running_preds["ae_gbt"].to_numpy(dtype=float), ae_target)),
        "ae_naive_1": nanmedian_safe(ape_paper(np.ones(len(ae_target)), ae_target)),
        "ae_mae_gbt_live": nanmedian_safe(np.abs(ae_gbt_live_pred - np.maximum(ae_target, 0.0))),
        "cep_gbt_running": nanmedian_safe(ape(running_preds["cep_gbt"].to_numpy(dtype=float), cep_target)),
        "cep_gbt_live": nanmedian_safe(ape(live_preds["cep_gbt"].to_numpy(dtype=float), cep_target)),
        "cep_cemh": nanmedian_safe(ape(cemh_pred, cep_target)),
        "cep_naive_last_trade": nanmedian_safe(ape(last_trade_price, cep_target)),
        "cep_naive_book_mid": nanmedian_safe(ape(book_midpoint, cep_target)),
    }


def build_summary_table(records: list[dict]) -> pd.DataFrame:
    """Aggregate metrics across seeds (mean, min, max) for each common-value weight."""
    raw_df = pd.DataFrame(records)
    metric_cols = [col for col in raw_df.columns if col not in ("common_weight", "seed")]
    summary_rows = []
    for common_weight in COMMON_WEIGHTS:
        subset = raw_df[raw_df["common_weight"] == common_weight]
        if subset.empty:
            continue
        row = {"common_weight": common_weight, "n_seeds": len(subset)}
        for col in metric_cols:
            vals = subset[col].dropna()
            row[f"{col}_mean"] = round(float(vals.mean()), 4) if len(vals) else np.nan
            row[f"{col}_min"] = round(float(vals.min()), 4) if len(vals) else np.nan
            row[f"{col}_max"] = round(float(vals.max()), 4) if len(vals) else np.nan
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


X_LABEL = "Common-value weight w"
LINE_STYLE = dict(marker="o", markersize=4.5, lw=2)

# Model-error panels: (title, y-label, legend position, [(column, label, colour, linestyle), ...]).
ERROR_PANELS = [
    (
        "(b) Allocative Efficiency (AE) Error", "Median APE (Paper Eq. 9)", "upper left",
        [
            ("ae_gbt_live", "GBT (live)", "tab:blue", "-"),
            ("ae_ob_rlm_live", "OB-RLM (live)", "tab:green", "--"),
            ("ae_gbt_running", "GBT (paper)", "tab:purple", "-."),
            ("ae_naive_1", "Always 1 (EMH)", "tab:gray", ":"),
        ],
    ),
    (
        "(c) Equilibrium Price (CEP) Error", "Median APE", "upper right",
        [
            ("cep_gbt_running", "GBT (paper)", "tab:blue", "-"),
            ("cep_gbt_live", "GBT (live)", "tab:orange", "--"),
            ("cep_naive_book_mid", "Book midpoint", "tab:green", "-"),
            ("cep_naive_last_trade", "Last trade (1+ deals)", "tab:red", ":"),
        ],
    ),
]


def plot_dial_curves(summary_df: pd.DataFrame, output_path: Path) -> plt.Figure:
    """Plot market mechanics, AE error, and CEP error across common-value weights.

    Saves the figure to output_path and returns it; the caller closes it.
    """
    weights = summary_df["common_weight"].to_numpy()
    show_band = bool((summary_df["n_seeds"] > 1).any())
    fig, (ax_market, ax_ae, ax_cep) = plt.subplots(1, 3, figsize=(15.0, 4.6))

    # Panel (a): true efficiency on the left axis, trades per round on the right one
    ax_market.plot(weights, summary_df["true_efficiency_median_mean"], label="True Median AE", color="tab:blue", **LINE_STYLE)
    ax_trades = ax_market.twinx()
    ax_trades.plot(
        weights, summary_df["trades_per_round_mean"], label="Median trades/round",
        color="tab:orange", linestyle="--", marker="s", markersize=4.5, lw=2,
    )
    if show_band:
        for ax, column, color in (
            (ax_market, "true_efficiency_median", "tab:blue"),
            (ax_trades, "trades_per_round", "tab:orange"),
        ):
            ax.fill_between(weights, summary_df[f"{column}_min"], summary_df[f"{column}_max"], color=color, alpha=0.15)
    ax_market.set_ylim(0.0, 1.05)
    ax_market.set_ylabel("True Median AE", color="tab:blue")
    ax_trades.set_ylabel("Median trades per round", color="tab:orange")
    ax_market.set_title("(a) Market Mechanics vs. w")
    handles, labels = zip(*[
        pair for ax in (ax_market, ax_trades) for pair in zip(*ax.get_legend_handles_labels())
    ])
    ax_market.legend(handles, labels, loc="lower left", fontsize=8)

    # Panels (b) and (c): same recipe, different metrics
    for ax, (title, ylabel, legend_loc, curves) in zip((ax_ae, ax_cep), ERROR_PANELS):
        for column, label, color, linestyle in curves:
            ax.plot(weights, summary_df[f"{column}_mean"], label=label, color=color, linestyle=linestyle, **LINE_STYLE)
            if show_band:
                ax.fill_between(weights, summary_df[f"{column}_min"], summary_df[f"{column}_max"], color=color, alpha=0.15)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc=legend_loc, fontsize=8)

    for ax in (ax_market, ax_ae, ax_cep):
        ax.set_xlabel(X_LABEL)
        ax.grid(alpha=0.25)

    fig.suptitle("Common-Value Weight Dial: v_i(w) = V + (1 - w)(v_i^lab - V)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    return fig


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 1

    models = {}
    for model_kind, model_path in MODELS.items():
        with open(model_path, "rb") as file_handle:
            models[model_kind] = pickle.load(file_handle)

    stored_results = json.loads(JSON_PATH.read_text()) if JSON_PATH.exists() else {}
    for seed in range(n_seeds):
        for common_weight in COMMON_WEIGHTS:
            result_key = f"{common_weight:.2f}|{seed}"
            if result_key in stored_results:
                continue
            metrics = score_common_weight(common_weight, seed, models)
            stored_results[result_key] = metrics
            JSON_PATH.write_text(json.dumps(stored_results, indent=2))
            print(
                f"w={common_weight:.2f} seed={seed}: true_AE={metrics['true_efficiency_median']:.3f} "
                f"trades={metrics['trades_per_round']:.1f} AE_gbt_live={metrics['ae_gbt_live']:.3f} "
                f"CE_gbt_paper={metrics['cep_gbt_running']:.3f} CE_bookmid={metrics['cep_naive_book_mid']:.3f}",
                flush=True,
            )

    active_records = [
        stored_results[f"{common_weight:.2f}|{seed}"]
        for seed in range(n_seeds)
        for common_weight in COMMON_WEIGHTS
        if f"{common_weight:.2f}|{seed}" in stored_results
    ]
    summary_df = build_summary_table(active_records)
    summary_df.to_csv(CSV_PATH, index=False)
    plt.close(plot_dial_curves(summary_df, PLOT_PATH))

    display_cols = [
        "common_weight", "n_seeds", "true_efficiency_median_mean", "trades_per_round_mean",
        "zero_trade_rounds_pct_mean", "ae_gbt_live_mean", "ae_ob_rlm_live_mean",
        "ae_naive_1_mean", "ae_mae_gbt_live_mean", "cep_gbt_running_mean",
        "cep_gbt_live_mean", "cep_naive_book_mid_mean", "cep_naive_last_trade_mean",
    ]
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n" + summary_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
