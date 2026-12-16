"""Stage 2: Compute late intraday settlement benchmarks from OMIE trades_202312.zip."""

from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRADES_ZIP = ROOT / "data" / "trades_202312.zip"
AUDIT_CSV = ROOT / "results" / "market_audit.csv"
DAY_AHEAD_CSV = ROOT / "results" / "omie_day_ahead_matched.csv"
OUT_CSV = ROOT / "results" / "omie_late_intraday_matched.csv"
SPAIN_AREA = "10YES-REE------0"
WINDOW_MINUTES = (15, 30, 60)
TRADE_COLS = ["Contrato", "Zona compra", "Zona venta", "Precio", "Cantidad", "Momento casación"]


def agg_window(window_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Trade count, volume, median and VWAP per contract in one time window."""
    grouped = window_df.groupby("contract_id").agg(
        **{
            f"{prefix}_n_trades": ("Precio", "size"),
            f"{prefix}_total_mwh": ("Cantidad", "sum"),
            f"{prefix}_median": ("Precio", "median"),
            "_price_volume": ("price_volume", "sum"),
        }
    )
    grouped[f"{prefix}_vwap"] = grouped["_price_volume"] / grouped[f"{prefix}_total_mwh"].where(grouped[f"{prefix}_total_mwh"] > 0)
    grouped[f"{prefix}_total_mwh"] = grouped[f"{prefix}_total_mwh"].round(3)
    return grouped.drop(columns="_price_volume")


contracts = pd.read_csv(AUDIT_CSV, usecols=["contract_id", "day", "hour"])
contracts["Contrato"] = contracts["contract_id"].str.split("|").str[1]
contracts["delivery_start_cet"] = pd.to_datetime(contracts["Contrato"].str.split("-").str[0], format="%Y%m%d %H:%M")
contracts["gate_closure_cet"] = contracts["delivery_start_cet"] - pd.Timedelta(hours=1)

target_contracts = set(contracts["Contrato"])
with zipfile.ZipFile(TRADES_ZIP) as trades_zip:
    daily_trade_frames = [
        pd.read_csv(
            trades_zip.open(f"trades_{day}.1"),
            sep=";",
            skiprows=2,
            encoding="latin-1",
            decimal=",",
            thousands=".",
            usecols=TRADE_COLS,
        )
        .dropna(subset=["Contrato"])
        .assign(day=int(day))
        for day in contracts["day"].unique()
    ]

trades = pd.concat(daily_trade_frames, ignore_index=True)
trades = trades[trades["Contrato"].isin(target_contracts) & ((trades["Zona compra"] == SPAIN_AREA) | (trades["Zona venta"] == SPAIN_AREA))].copy()
trades["trade_timestamp"] = pd.to_datetime(trades["Momento casación"], dayfirst=True, format="mixed")
trades = trades.merge(contracts[["contract_id", "day", "Contrato", "gate_closure_cet"]], on=["day", "Contrato"], how="inner")
assert (trades["trade_timestamp"] <= trades["gate_closure_cet"]).all(), "Found trade after gate closure"

trades["price_volume"] = trades["Precio"] * trades["Cantidad"]
trades["is_spain_only"] = (trades["Zona compra"] == SPAIN_AREA) & (trades["Zona venta"] == SPAIN_AREA)

late_summary = contracts[["contract_id", "day", "hour", "delivery_start_cet", "gate_closure_cet"]].set_index("contract_id")
trade_totals = trades.groupby("contract_id").agg(
    last_trade_timestamp=("trade_timestamp", "max"),
    n_trades_total=("Precio", "size"),
    n_trades_spain_only_total=("is_spain_only", "sum"),
)
trade_totals["cross_border_share"] = (
    (trade_totals["n_trades_total"] - trade_totals["n_trades_spain_only_total"]) / trade_totals["n_trades_total"]
).round(4)
late_summary = late_summary.join(trade_totals)

for window_min in WINDOW_MINUTES:
    window_trades = trades[trades["trade_timestamp"] >= trades["gate_closure_cet"] - pd.Timedelta(minutes=window_min)]
    for scope, mask in (("spain_involved", slice(None)), ("spain_only", window_trades["is_spain_only"])):
        prefix = f"late_{window_min}m_{scope}"
        late_summary = late_summary.join(agg_window(window_trades.loc[mask], prefix))
        late_summary[f"{prefix}_n_trades"] = late_summary[f"{prefix}_n_trades"].fillna(0).astype(int)
        late_summary[f"{prefix}_total_mwh"] = late_summary[f"{prefix}_total_mwh"].fillna(0.0)

late_summary = late_summary.reset_index().sort_values(["day", "hour"]).reset_index(drop=True)
late_summary.to_csv(OUT_CSV, index=False)

print(f"Saved {len(late_summary)} contracts to {OUT_CSV}")
print(f"Median cross-border share (all trades in archive day): {late_summary['cross_border_share'].median():.3f}")
print("\nContract coverage (out of 100):")
for scope in ("spain_involved", "spain_only"):
    for window_min in WINDOW_MINUTES:
        trade_counts = late_summary[f"late_{window_min}m_{scope}_n_trades"]
        print(f"  {scope:15s} {window_min:2d}m | >=1: {(trade_counts>=1).sum():3d} | >=3: {(trade_counts>=3).sum():3d} | >=5: {(trade_counts>=5).sum():3d}")

for window_min in (30, 60):
    scope_diff = (late_summary[f"late_{window_min}m_spain_involved_vwap"] - late_summary[f"late_{window_min}m_spain_only_vwap"]).abs().dropna()
    print(f"Median |spain_involved - spain_only| {window_min}m VWAP: {scope_diff.median():.3f} EUR/MWh (n={len(scope_diff)})")

day_ahead = pd.read_csv(DAY_AHEAD_CSV, usecols=["contract_id", "da_price_es_eur_per_mwh"])
merged_with_da = late_summary.merge(day_ahead, on="contract_id")
da_premium = (merged_with_da["da_price_es_eur_per_mwh"] - merged_with_da["late_30m_spain_involved_vwap"]).dropna()
print(f"DA minus late-30m VWAP (Ito-Reguant check): median={da_premium.median():.2f}, mean={da_premium.mean():.2f} EUR/MWh (n={len(da_premium)})")
