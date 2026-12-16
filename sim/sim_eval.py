"""Run every simulated scenario and score the lab-trained models against the answer key.

For each scenario in sim_market.SCENARIOS (one lab rule broken at a time):
  * market check: traders, offers, trades per round, true efficiency, overlap
  * median absolute percentage error of each model, overall and in round 1 before
    any deal, for models trained on the paper's features ("running") and on
    waiting-only features ("live"), next to naive guesses:
      efficiency = 1 (EMH), fair price = last trade price (EMH),
      fair price = midpoint of the waiting book (best bid and best ask).
The lab row in the output is the held-out lab test (5-fold CV on the lab data).

Run from the repo folder (see README):
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. \
  python sim_eval.py [scenario names ...]
With names, only those scenarios are run and merged into the saved results.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sim_support import BUY_COLS, SELL_COLS, ape, predict, recompute
from sim_market import SCENARIOS, simulate

OUT = Path("sim/results")
MODELS = {"running": "model_cache/ikica_full_models.pkl", "live": "model_cache/ikica_live_models.pkl"}
K = ["treatment", "game", "round"]


def med(x, mask=None):
    """Median ignoring NaN, optionally on a row mask; None if nothing is finite."""
    x = np.asarray(x, float)
    if mask is not None:
        x = x[np.asarray(mask)]
    return round(float(np.nanmedian(x)), 3) if np.isfinite(x).any() else None


def market_check(orders, snaps, live):
    """Descriptive statistics of a simulated market (traders, offers, trades, efficiency, overlap)."""
    g = orders.groupby(K)
    real = orders[orders["id"] < 10000]
    both = (live[BUY_COLS[-1]] > 0) & (live[SELL_COLS[0]] > 0)
    crossed = (live[BUY_COLS[-1]] >= live[SELL_COLS[0]]) & both
    return {
        "traders_per_round": float(real.groupby(K)["id"].nunique().median()),
        "offers_per_round": float(g.size().median()),
        "trades_per_round": float(g["match_time"].apply(lambda s: s.notna().sum() / 2).median()),
        "true_efficiency_median": med(snaps.groupby(K)["allocative_efficiency_round"].first()),
        "true_efficiency_mean": round(float(snaps.groupby(K)["allocative_efficiency_round"].first().mean()), 3),
        "waiting_book_overlap_pct": round(100 * float(crossed[both].mean()), 1),
    }


def score(cfg, models):
    """Simulate one scenario and return the median error of every model and simple guess."""
    orders, snaps = simulate(cfg)
    feats = {}
    for kind in ("running", "live"):
        d = snaps.copy()
        d[BUY_COLS + SELL_COLS] = recompute(orders, d, kind)
        feats[kind] = d
    out = {"market": market_check(orders, snaps, feats["live"])}
    d = feats["live"]
    early = ((d["round"] == 1) & (d["n_unique_deals_round"] == 0)).to_numpy()
    ae_t, ce_t = d["allocative_efficiency_round"].to_numpy(float), d["ce_round"].to_numpy(float)
    err = {}
    for kind in ("running", "live"):
        p = predict(feats[kind], BUY_COLS + SELL_COLS, models[kind])
        for m, tgt in (("ae_gbt", ae_t), ("ae_ob_rlm", ae_t), ("cep_gbt", ce_t)):
            e = ape(p[m].astype(float).to_numpy(), tgt)
            err[f"{m}_{kind}"] = {"overall": med(e), "round1_no_deals": med(e, early)}
        if kind == "live":
            e = ape(p["cep_cemh"].astype(float).to_numpy(), ce_t)
            err["cep_cemh"] = {"overall": med(e), "round1_no_deals": None}
    e = ape(np.ones(len(d)), ae_t)
    err["ae_naive_1"] = {"overall": med(e), "round1_no_deals": med(e, early)}
    e = ape(d["realized_price"].to_numpy(float), ce_t)
    err["cep_naive_last_trade"] = {"overall": med(e), "round1_no_deals": None}
    bid, ask = d[BUY_COLS[-1]].to_numpy(float), d[SELL_COLS[0]].to_numpy(float)
    mid = np.where((bid > 0) & (ask > 0), (bid + ask) / 2, np.nan)
    e = ape(mid, ce_t)
    err["cep_naive_book_mid"] = {"overall": med(e), "round1_no_deals": med(e, early)}
    out["median_abs_pct_error"] = err
    return out


def main():
    """Score the scenarios named on the command line (default: all) and write JSON and CSV tables."""
    OUT.mkdir(exist_ok=True)
    models = {}
    for kind, path in MODELS.items():
        with open(path, "rb") as f:
            models[kind] = pickle.load(f)
    pick = set(sys.argv[1:])
    old = OUT / "scenarios.json"
    report = json.loads(old.read_text()) if pick and old.exists() else {}
    for cfg in SCENARIOS:
        if pick and cfg.name not in pick:
            continue
        report[cfg.name] = score(cfg, models)
        print(cfg.name, json.dumps(report[cfg.name]["market"]), flush=True)
    report = {c.name: report[c.name] for c in SCENARIOS if c.name in report}  # keep order
    (OUT / "scenarios.json").write_text(json.dumps(report, indent=2))

    rows = []
    for name, r in report.items():
        e = r["median_abs_pct_error"]
        rows.append({"scenario": name, "true_eff": r["market"]["true_efficiency_median"],
                     "trades": r["market"]["trades_per_round"],
                     "AE_gbt_live": e["ae_gbt_live"]["overall"], "AE_rlm_live": e["ae_ob_rlm_live"]["overall"],
                     "AE_naive1": e["ae_naive_1"]["overall"],
                     "CE_gbt_live": e["cep_gbt_live"]["overall"], "CE_gbt_paper": e["cep_gbt_running"]["overall"],
                     "CE_cemh": e["cep_cemh"]["overall"], "CE_last": e["cep_naive_last_trade"]["overall"],
                     "CE_bookmid": e["cep_naive_book_mid"]["overall"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "scenarios_table.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
