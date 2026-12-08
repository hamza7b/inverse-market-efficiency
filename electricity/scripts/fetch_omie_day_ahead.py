#!/usr/bin/env python3
"""Stage 1: Retrieve and match OMIE December 2023 Spanish day-ahead hourly prices.

Uses `OMIEData` (`OMIEMarginalPriceFileImporter`), which downloads OMIE's official
`INT_PBC_EV_H_1_{DD}_{MM}_{YYYY}_{DD}_{MM}_{YYYY}.TXT` reports (edition 1,
Europe/Madrid CET UTC+1), and matches them to the 100 contracts in `results/market_audit.csv`.
"""

from pathlib import Path
import datetime as dt
import pandas as pd
from OMIEData.DataImport.omie_marginalprice_importer import OMIEMarginalPriceFileImporter
from OMIEData.Enums.all_enums import DataTypeInMarginalPriceFile

ROOT = Path(__file__).resolve().parent.parent
AUDIT_CSV = ROOT / "results" / "market_audit.csv"
OUT_CSV = ROOT / "results" / "omie_day_ahead_matched.csv"
URL_TMPL = (
    "https://www.omie.es/sites/default/files/dados/AGNO_{yyyy}/MES_{mm}/TXT/"
    "INT_PBC_EV_H_1_{dd}_{mm}_{yyyy}_{dd}_{mm}_{yyyy}.TXT"
)

df = OMIEMarginalPriceFileImporter(
    date_ini=dt.datetime(2023, 12, 1),
    date_end=dt.datetime(2023, 12, 31),
).read_to_dataframe(verbose=False)

# assert df["H25"].isna().all(), "Unexpected 25th hour (DST transition) in Dec 2023"

hour_cols = [f"H{k}" for k in range(1, 25)]
es = df.loc[df["CONCEPT"] == str(DataTypeInMarginalPriceFile.PRICE_SPAIN), ["DATE", *hour_cols]]
long = es.melt(id_vars="DATE", value_vars=hour_cols, var_name="period_str", value_name="da_price_es_eur_per_mwh")
long["omie_period"] = long["period_str"].str.slice(1).astype(int)
long["hour"] = long["omie_period"] - 1
long["day"] = pd.to_datetime(long["DATE"]).dt.strftime("%Y%m%d").astype(int)

audit = pd.read_csv(AUDIT_CSV, usecols=["contract_id", "day", "hour", "first_observed_order"])
matched = audit.merge(long[["day", "hour", "omie_period", "da_price_es_eur_per_mwh"]], on=["day", "hour"], how="inner")
matched["da_edition"] = 1
matched["timezone"] = "Europe/Madrid (CET, UTC+1)"
matched["source_url"] = matched["day"].astype(str).map(
    lambda d: URL_TMPL.format(yyyy=d[:4], mm=d[4:6], dd=d[6:8])
)

assert len(matched) == len(audit) == 100, f"Expected 100 matched rows, got {len(matched)}"
assert matched["da_price_es_eur_per_mwh"].notna().all(), "Missing DA price in matched output"

matched.sort_values(["day", "hour"]).to_csv(OUT_CSV, index=False)
print(f"Saved {len(matched)} matched contracts to {OUT_CSV}")
print(matched.head(10).to_string(index=False))




