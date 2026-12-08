"""Stage 2: Compute late intraday settlement benchmarks from OMIE trades_202312.zip."""

from pathlib import Path
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRADES_ZIP = ROOT / "trades_202312.zip"
AUDIT_CSV = ROOT / "results" / "market_audit.csv"
DA_CSV = ROOT / "results" / "omie_day_ahead_matched.csv"
OUT_CSV = ROOT / "results" / "omie_late_intraday_matched.csv"
AREA = "10YES-REE------0"
WINDOWS = (15, 30, 60)
COLS = ["Contrato", "Zona compra", "Zona venta", "Precio", "Cantidad", "Momento casación"]


def agg_window(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    g = df.groupby("contract_id").agg(
        **{
            f"{prefix}_n_trades": ("Precio", "size"),
            f"{prefix}_total_mwh": ("Cantidad", "sum"),
            f"{prefix}_median": ("Precio", "median"),
            "_pv": ("pv", "sum"),
        }
    )
    g[f"{prefix}_vwap"] = g["_pv"] / g[f"{prefix}_total_mwh"].where(g[f"{prefix}_total_mwh"] > 0)
    g[f"{prefix}_total_mwh"] = g[f"{prefix}_total_mwh"].round(3)
    return g.drop(columns="_pv")


base = pd.read_csv(AUDIT_CSV, usecols=["contract_id", "day", "hour"])
base["Contrato"] = base["contract_id"].str.split("|").str[1]
base["delivery_start_cet"] = pd.to_datetime(base["Contrato"].str.split("-").str[0], format="%Y%m%d %H:%M")
base["gate_closure_cet"] = base["delivery_start_cet"] - pd.Timedelta(hours=1)

wanted = set(base["Contrato"])
with zipfile.ZipFile(TRADES_ZIP) as zf:
    parts = [
        pd.read_csv(zf.open(f"trades_{day}.1"), sep=";", skiprows=2, encoding="latin-1", decimal=",", thousands=".", usecols=COLS)
        .dropna(subset=["Contrato"])
        .assign(day=int(day))
        for day in base["day"].unique()
    ]

trades = pd.concat(parts, ignore_index=True)
trades = trades[trades["Contrato"].isin(wanted) & ((trades["Zona compra"] == AREA) | (trades["Zona venta"] == AREA))].copy()
trades["ts"] = pd.to_datetime(trades["Momento casación"], dayfirst=True, format="mixed")
trades = trades.merge(base[["contract_id", "day", "Contrato", "gate_closure_cet"]], on=["day", "Contrato"], how="inner")
assert (trades["ts"] <= trades["gate_closure_cet"]).all(), "Found trade after gate closure"

trades["pv"] = trades["Precio"] * trades["Cantidad"]
trades["is_es_only"] = (trades["Zona compra"] == AREA) & (trades["Zona venta"] == AREA)

out = base[["contract_id", "day", "hour", "delivery_start_cet", "gate_closure_cet"]].set_index("contract_id")
tot = trades.groupby("contract_id").agg(
    last_trade_timestamp=("ts", "max"),
    n_trades_total=("Precio", "size"),
    n_trades_spain_only_total=("is_es_only", "sum"),
)
tot["cross_border_share"] = ((tot["n_trades_total"] - tot["n_trades_spain_only_total"]) / tot["n_trades_total"]).round(4)
out = out.join(tot)

for w in WINDOWS:
    sub = trades[trades["ts"] >= trades["gate_closure_cet"] - pd.Timedelta(minutes=w)]
    for scope, mask in (("spain_involved", slice(None)), ("spain_only", sub["is_es_only"])):
        prefix = f"late_{w}m_{scope}"
        out = out.join(agg_window(sub.loc[mask], prefix))
        out[f"{prefix}_n_trades"] = out[f"{prefix}_n_trades"].fillna(0).astype(int)
        out[f"{prefix}_total_mwh"] = out[f"{prefix}_total_mwh"].fillna(0.0)

out = out.reset_index().sort_values(["day", "hour"]).reset_index(drop=True)
out.to_csv(OUT_CSV, index=False)

print(f"Saved {len(out)} contracts to {OUT_CSV}")
print(f"Median cross-border share (all trades in archive day): {out['cross_border_share'].median():.3f}")
print("\nContract coverage (out of 100):")
for scope in ("spain_involved", "spain_only"):
    for w in WINDOWS:
        cnt = out[f"late_{w}m_{scope}_n_trades"]
        print(f"  {scope:15s} {w:2d}m | >=1: {(cnt>=1).sum():3d} | >=3: {(cnt>=3).sum():3d} | >=5: {(cnt>=5).sum():3d}")

for w in (30, 60):
    diff = (out[f"late_{w}m_spain_involved_vwap"] - out[f"late_{w}m_spain_only_vwap"]).abs().dropna()
    print(f"Median |spain_involved - spain_only| {w}m VWAP: {diff.median():.3f} EUR/MWh (n={len(diff)})")

da = pd.read_csv(DA_CSV, usecols=["contract_id", "da_price_es_eur_per_mwh"])
m = out.merge(da, on="contract_id")
prem = (m["da_price_es_eur_per_mwh"] - m["late_30m_spain_involved_vwap"]).dropna()
print(f"DA minus late-30m VWAP (Ito-Reguant check): median={prem.median():.2f}, mean={prem.mean():.2f} EUR/MWh (n={len(prem)})")
