"""Stage 3: Build prospective evaluation checkpoints and simple baselines."""

from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
TRADES_ZIP = ROOT / "data" / "trades_202312.zip"
SPAIN_AREA = "10YES-REE------0"

snaps = pd.read_csv(RESULTS_DIR / "omie_stageaware_all_snapshots.csv", parse_dates=["timestamp"])
audit = pd.read_csv(
    RESULTS_DIR / "market_audit.csv",
    usecols=["contract_id", "day", "hour", "first_observed_order"],
    parse_dates=["first_observed_order"],
)
day_ahead = pd.read_csv(RESULTS_DIR / "omie_day_ahead_matched.csv", usecols=["contract_id", "da_price_es_eur_per_mwh"])
late_cols = [
    "contract_id", "delivery_start_cet", "gate_closure_cet",
    "late_15m_spain_involved_vwap", "late_30m_spain_involved_vwap",
    "late_30m_spain_involved_median", "late_60m_spain_involved_vwap",
    "late_30m_spain_only_vwap",
]
late_intraday = pd.read_csv(
    RESULTS_DIR / "omie_late_intraday_matched.csv",
    usecols=late_cols,
    parse_dates=["delivery_start_cet", "gate_closure_cet"],
)

snaps = (
    snaps.merge(audit, on="contract_id", how="left")
    .merge(day_ahead, on="contract_id", how="left")
    .merge(late_intraday, on="contract_id", how="left")
)
snaps["mins_since_first_order"] = (snaps["timestamp"] - snaps["first_observed_order"]).dt.total_seconds() / 60.0
snaps["mins_to_gate_closure"] = (snaps["gate_closure_cet"] - snaps["timestamp"]).dt.total_seconds() / 60.0
snaps["mins_to_delivery"] = (snaps["delivery_start_cet"] - snaps["timestamp"]).dt.total_seconds() / 60.0
snaps["both_sides_visible"] = (snaps["n_visible_buyer_submissions_to_date"] > 0) & (snaps["n_visible_seller_submissions_to_date"] > 0)

has_both_sides = snaps["both_sides_visible"]
snaps["baseline_midpoint_best"] = np.where(
    has_both_sides, (snaps["running_buyer_bid_quant_10"] + snaps["running_seller_bid_quant_00"]) / 2.0, np.nan
)
snaps["baseline_midpoint_median"] = np.where(
    has_both_sides, (snaps["running_buyer_bid_quant_05"] + snaps["running_seller_bid_quant_05"]) / 2.0, np.nan
)
snaps["baseline_da_price"] = snaps["da_price_es_eur_per_mwh"]

audit["Contrato"] = audit["contract_id"].str.split("|").str[1]
target_contracts = set(audit["Contrato"])
trade_cols = ["Contrato", "Zona compra", "Zona venta", "Precio", "Cantidad", "Momento casación"]
with zipfile.ZipFile(TRADES_ZIP) as trades_zip:
    daily_trade_frames = [
        pd.read_csv(
            trades_zip.open(f"trades_{day}.1"),
            sep=";",
            skiprows=2,
            encoding="latin-1",
            decimal=",",
            thousands=".",
            usecols=trade_cols,
        )
        .dropna(subset=["Contrato"])
        .assign(day=int(day))
        for day in audit["day"].unique()
    ]

trades = pd.concat(daily_trade_frames, ignore_index=True)
trades = trades[trades["Contrato"].isin(target_contracts) & ((trades["Zona compra"] == SPAIN_AREA) | (trades["Zona venta"] == SPAIN_AREA))].copy()
trades["trade_timestamp"] = pd.to_datetime(trades["Momento casación"], dayfirst=True, format="mixed")
trades = trades.merge(audit[["contract_id", "day", "Contrato"]], on=["day", "Contrato"], how="inner")
trades = trades.sort_values(["contract_id", "trade_timestamp"], kind="mergesort")
trades["cum_trade_count"] = trades.groupby("contract_id").cumcount() + 1
trades["cum_price_volume"] = (trades["Precio"] * trades["Cantidad"]).groupby(trades["contract_id"]).cumsum()
trades["cum_qty"] = trades["Cantidad"].groupby(trades["contract_id"]).cumsum()
trades["baseline_running_vwap"] = trades["cum_price_volume"] / trades["cum_qty"].where(trades["cum_qty"] > 0)
trades["baseline_last_trade"] = trades["Precio"]

trades_by_timestamp = trades.drop_duplicates(["contract_id", "trade_timestamp"], keep="last").sort_values("trade_timestamp")
snaps = snaps.sort_values("timestamp").reset_index(drop=True)
snaps = pd.merge_asof(
    snaps,
    trades_by_timestamp[["contract_id", "trade_timestamp", "cum_trade_count", "baseline_last_trade", "baseline_running_vwap"]],
    left_on="timestamp",
    right_on="trade_timestamp",
    by="contract_id",
    direction="backward",
)
assert (snaps["cum_trade_count"].fillna(0).astype(int) == snaps["n_spain_involved_trades_to_date"]).all(), (
    "Trade count mismatch vs snapshot table"
)
snaps = snaps.drop(columns=["cum_trade_count", "trade_timestamp"]).sort_values(["contract_id", "mode", "timestamp"]).reset_index(drop=True)

quantile_cols = [col for col in snaps.columns if col.startswith("running_buyer_bid_quant_") or col.startswith("running_seller_bid_quant_")]
snaps_out = snaps.drop(columns=quantile_cols)
snaps_out.to_csv(RESULTS_DIR / "omie_eval_snapshots.csv", index=False)

regular_snaps = snaps_out[snaps_out["snapshot_type"] == "regular_5min"]
pretrade_snaps = snaps_out[snaps_out["phase"] == "before_first_trade"]
checkpoint_rules = [
    ("open_5m", True, regular_snaps, "first"),
    ("open_15m", True, regular_snaps[regular_snaps["mins_since_first_order"] >= 15], "first"),
    ("open_30m", True, regular_snaps[regular_snaps["mins_since_first_order"] >= 30], "first"),
    ("open_60m", True, regular_snaps[regular_snaps["mins_since_first_order"] >= 60], "first"),
    ("rem_120m", True, regular_snaps[regular_snaps["mins_to_gate_closure"] >= 120], "last"),
    ("rem_60m", True, regular_snaps[regular_snaps["mins_to_gate_closure"] >= 60], "last"),
    ("rem_30m", True, regular_snaps[regular_snaps["mins_to_gate_closure"] >= 30], "last"),
    ("diag_pretrade_first_both", False, pretrade_snaps[pretrade_snaps["both_sides_visible"]], "first"),
    ("diag_pretrade_last", False, pretrade_snaps, "last"),
]
checkpoint_frames = []
for name, is_prospective, subset, pick in checkpoint_rules:
    picked = subset.sort_values("timestamp").drop_duplicates(["mode", "contract_id"], keep=pick).copy()
    picked.insert(0, "checkpoint", name)
    picked.insert(1, "is_prospective", is_prospective)
    checkpoint_frames.append(picked)

checkpoints = pd.concat(checkpoint_frames, ignore_index=True)
checkpoints.to_csv(RESULTS_DIR / "omie_eval_checkpoints.csv", index=False)

print(f"Saved {len(snaps_out)} snapshot rows -> {RESULTS_DIR / 'omie_eval_snapshots.csv'}")
print(f"Saved {len(checkpoints)} checkpoint rows -> {RESULTS_DIR / 'omie_eval_checkpoints.csv'}\n")

coverage_cols = [
    "both_sides_visible", "baseline_midpoint_best", "baseline_midpoint_median",
    "baseline_da_price", "baseline_last_trade", "baseline_running_vwap",
    "cep_original_eur_per_mwh", "cep_early_clean_gated_eur_per_mwh", "cep_early_augmented_gated_eur_per_mwh",
]
primary_checkpoints = checkpoints[checkpoints["mode"] == "all_submissions"]
coverage_rows = []
for name, is_prospective, *_ in checkpoint_rules:
    checkpoint_slice = primary_checkpoints[primary_checkpoints["checkpoint"] == name]
    coverage_row = {
        "checkpoint": name,
        "prosp": is_prospective,
        "n": len(checkpoint_slice),
        "pre_trade": int((checkpoint_slice["phase"] == "before_first_trade").sum()),
    }
    for col in coverage_cols:
        short = col.replace("baseline_", "").replace("_eur_per_mwh", "")
        coverage_row[short] = int(checkpoint_slice[col].sum()) if checkpoint_slice[col].dtype == bool else int(checkpoint_slice[col].notna().sum())
    coverage_rows.append(coverage_row)
print(pd.DataFrame(coverage_rows).to_string(index=False))
