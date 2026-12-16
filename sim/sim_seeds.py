"""Repeat sim_eval's scoring with more random seeds, to see how solid the numbers are.

Seed 0 is the run already saved in sim/results/scenarios.json (same code path).
Each extra (scenario, seed) result is saved as soon as it is done in
sim/results/seeds.json, so a stopped run can resume where it left off.

Summary (sim/results/seeds_summary.csv): for every scenario and score, the mean and
the min-max over seeds of the median error, and for each model-vs-simple-guess pair
in how many seeds the model had the lower error.

Run from the repo folder (see README):
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. \
  python sim_seeds.py [n_extra_seeds, default 4]
"""
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

from sim_eval import MODELS, score
from sim_market import SCENARIOS

OUT = Path("sim/results")
STORE = OUT / "seeds.json"
SCORES = {"AE_gbt_live": "ae_gbt_live", "AE_rlm_live": "ae_ob_rlm_live", "AE_naive1": "ae_naive_1",
          "CE_gbt_live": "cep_gbt_live", "CE_gbt_paper": "cep_gbt_running", "CE_cemh": "cep_cemh",
          "CE_last": "cep_naive_last_trade", "CE_bookmid": "cep_naive_book_mid"}
DUELS = [("AE_gbt_live", "AE_naive1"), ("AE_rlm_live", "AE_naive1"),
         ("CE_gbt_paper", "CE_last"), ("CE_gbt_paper", "CE_bookmid"),
         ("CE_gbt_live", "CE_last"), ("CE_gbt_live", "CE_bookmid")]


def flat(r):
    """Flatten one scenario result into a single row of median errors."""
    e = r["median_abs_pct_error"]
    row = {k: e[v]["overall"] for k, v in SCORES.items()}
    row["true_eff"] = r["market"]["true_efficiency_median"]
    return row


def main():
    """Score extra seeds for every scenario and summarise. Seeds already saved are reused."""
    n_extra = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    store = json.loads(STORE.read_text()) if STORE.exists() else {}
    base = json.loads((OUT / "scenarios.json").read_text())
    for name, r in base.items():
        store.setdefault(f"{name}|0", r)
    models = {}
    for kind, path in MODELS.items():
        with open(path, "rb") as f:
            models[kind] = pickle.load(f)
    for seed in range(1, n_extra + 1):
        for cfg in SCENARIOS:
            key = f"{cfg.name}|{seed}"
            if key in store:
                continue
            store[key] = score(replace(cfg, seed=seed), models)
            STORE.write_text(json.dumps(store, indent=2))
            print("done", key, flush=True)

    rows = [dict(scenario=k.split("|")[0], seed=int(k.split("|")[1]), **flat(r)) for k, r in store.items()]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seeds_all.csv", index=False)
    out = []
    for cfg in SCENARIOS:
        d = df[df["scenario"] == cfg.name]
        if d.empty:
            continue
        rec = {"scenario": cfg.name, "n_seeds": len(d)}
        for c in ["true_eff"] + list(SCORES):
            rec[c] = f"{d[c].mean():.3f} [{d[c].min():.3f}-{d[c].max():.3f}]"
        for a, b in DUELS:
            rec[f"{a}<{b}"] = f"{int((d[a] < d[b]).sum())}/{len(d)}"
        out.append(rec)
    summary = pd.DataFrame(out)
    summary.to_csv(OUT / "seeds_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
