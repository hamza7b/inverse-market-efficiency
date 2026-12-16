"""Missing information as simulator scenarios.

Base market: the simulated `lab` scenario (nothing broken). Then hide part of the order book:
  * hide_traders  : each trader (per round) is invisible with prob 1 - v: all of their orders vanish.
  * delete_orders : each order is invisible with prob 1 - v, independently.
Only the order book is masked. The trade tape (deal count, last price) and the answer key
(fair price, efficiency from all traders' values) stay complete, as in the field where trades are public.
Scores: median absolute % error, split before the first trade of the round (no deals yet) and after,
against the share of orders that stayed visible. Baseline under the same mask: midpoint of the
visible waiting book (best visible bid and ask).

Run from the repo root:
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. \
  ~/venvs/inverse-markets/bin/python sim_masks.py [n_seeds, default 5]
Results: sim/results/masks_all.csv (per seed), masks_summary.csv, fig_masks.png. Resumes from masks_all.csv.
"""
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from sim_support import BUY_COLS, SELL_COLS, ape, predict, recompute
from sim_eval import MODELS
from sim_market import Config, simulate

OUT = Path("sim/results")
STORE = OUT / "masks_all.csv"
LEVELS = [0.8, 0.6, 0.4, 0.2]
MASKS = [("none", 1.0)] + [(m, v) for m in ("hide_traders", "delete_orders") for v in LEVELS]
K = ["treatment", "game", "round"]


def apply_mask(orders, kind, v, rng):
    """Return the order book with traders or orders hidden; v is the share kept visible."""
    if kind == "none":
        return orders
    if kind == "hide_traders":
        tr = orders[K + ["id"]].drop_duplicates()
        keep = tr[rng.random(len(tr)) < v]
        return orders.merge(keep, on=K + ["id"], how="inner")
    return orders[rng.random(len(orders)) < v]


def med(x, sel):
    """Median of the selected rows, ignoring NaN."""
    x = np.asarray(x, float)[sel]
    return float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan


def run_one(orders, snaps, kind, v, seed, models):
    """Errors of models and simple guesses for one mask, visibility level and seed."""
    rng = np.random.default_rng(1000 * seed + int(100 * v) + (0 if kind != "delete_orders" else 7))
    mo = apply_mask(orders, kind, v, rng)
    ce_t = snaps["ce_round"].to_numpy(float)
    ae_t = snaps["allocative_efficiency_round"].to_numpy(float)
    err = {}
    for fk in ("running", "live"):
        d = snaps.copy()
        d[BUY_COLS + SELL_COLS] = recompute(mo, d, fk)
        p = predict(d, BUY_COLS + SELL_COLS, models[fk])
        err[f"CE_gbt_{'paper' if fk == 'running' else 'live'}"] = ape(p["cep_gbt"].astype(float).to_numpy(), ce_t)
        if fk == "live":
            err["AE_gbt_live"] = ape(p["ae_gbt"].astype(float).to_numpy(), ae_t)
            err["AE_rlm_live"] = ape(p["ae_ob_rlm"].astype(float).to_numpy(), ae_t)
            bid, ask = d[BUY_COLS[-1]].to_numpy(float), d[SELL_COLS[0]].to_numpy(float)
            mid = np.where((bid > 0) & (ask > 0), (bid + ask) / 2, np.nan)
            err["CE_visible_mid"] = ape(mid, ce_t)
            empty = (d[BUY_COLS + SELL_COLS].to_numpy(float) == 0).all(1)
    err["CE_last"] = ape(snaps["realized_price"].to_numpy(float), ce_t)   # trade tape: not masked
    err["AE_naive1"] = ape(np.ones(len(snaps)), ae_t)
    nd = snaps["n_unique_deals_round"].to_numpy()
    rows = []
    for phase, sel in (("before_first_trade", nd == 0), ("after_first_trade", nd >= 1),
                       ("all", np.ones(len(nd), bool))):   # "all" = same rows as the scenario table:
        r = dict(mask=kind, level=v, seed=seed, phase=phase, visible_order_share=len(mo) / len(orders),
                 n_snapshots=int(sel.sum()), share_empty_book=float(empty[sel].mean()),
                 share_with_visible_mid=float(np.isfinite(mid[sel]).mean()))
        r.update({k: med(e, sel) for k, e in err.items()})
        both = sel & np.isfinite(mid)  # rows where the visible-mid baseline exists: paired comparison
        for k in ("CE_gbt_paper", "CE_gbt_live"):
            r[k + "_mid_rows"] = med(err[k], both)
        if phase == "before_first_trade":
            r["CE_last"] = np.nan  # no trade yet: last price is 0, not a guess
        rows.append(r)
    return rows


def main():
    """Run every missing (mask, level, seed) combination, then summarise. Saved rows are reused."""
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    models = {}
    for kind, path in MODELS.items():
        with open(path, "rb") as f:
            models[kind] = pickle.load(f)
    done = pd.read_csv(STORE) if STORE.exists() else pd.DataFrame(columns=["mask", "level", "seed"])
    have = set(zip(done["mask"], done["level"].astype(float), done["seed"].astype(int)))
    for seed in range(n_seeds):
        todo = [(m, v) for m, v in MASKS if (m, float(v), seed) not in have]
        if not todo:
            continue
        orders, snaps = simulate(replace(Config(), seed=seed))
        for m, v in todo:
            rows = run_one(orders, snaps, m, v, seed, models)
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(STORE, index=False)
            print("done", m, v, seed, flush=True)
    summarize(done)


def summarize(df):
    """Average over seeds and write the mask tables and figure."""
    cols = ["visible_order_share", "CE_gbt_paper", "CE_gbt_live", "CE_visible_mid", "CE_last",
            "CE_gbt_paper_mid_rows", "CE_gbt_live_mid_rows",
            "AE_gbt_live", "AE_rlm_live", "AE_naive1", "share_with_visible_mid"]
    g = df.groupby(["mask", "level", "phase"])
    s = g[cols].mean().round(3)
    for c in ("CE_gbt_paper", "CE_gbt_live", "CE_visible_mid", "AE_gbt_live"):
        s[c + "_min"], s[c + "_max"] = g[c].min().round(3), g[c].max().round(3)
    s["n_seeds"] = g.size()
    s["CE_gbt_live<visible_mid"] = g.apply(lambda d: f"{int((d.CE_gbt_live_mid_rows < d.CE_visible_mid).sum())}/{len(d)}")
    s["CE_gbt_paper<visible_mid"] = g.apply(lambda d: f"{int((d.CE_gbt_paper_mid_rows < d.CE_visible_mid).sum())}/{len(d)}")
    s = s.reset_index().sort_values(["phase", "mask", "level"], ascending=[False, True, False])
    s.to_csv(OUT / "masks_summary.csv", index=False)

    # rows to sit next to the scenario table: all snapshots, lab = nothing hidden
    tab = []
    for label, m, v in (("lab (nothing hidden)", "none", 1.0), ("40% of traders visible", "hide_traders", 0.4),
                        ("40% of orders visible", "delete_orders", 0.4)):
        d = df[(df["mask"] == m) & (df.level == v) & (df.phase == "all")]
        r = {"scenario": label, "n_seeds": len(d)}
        for c in ("AE_gbt_live", "AE_naive1", "CE_gbt_paper", "CE_visible_mid", "CE_last", "CE_gbt_paper_mid_rows",
                  "share_with_visible_mid"):
            r[c] = round(d[c].mean(), 3)
        r["AE_gbt_live<AE_naive1"] = f"{int((d.AE_gbt_live < d.AE_naive1).sum())}/{len(d)}"
        r["CE_gbt_paper<CE_last"] = f"{int((d.CE_gbt_paper < d.CE_last).sum())}/{len(d)}"
        r["CE_gbt_paper<CE_visible_mid (same rows)"] = f"{int((d.CE_gbt_paper_mid_rows < d.CE_visible_mid).sum())}/{len(d)}"
        tab.append(r)
    pd.DataFrame(tab).to_csv(OUT / "masks_scenarios.csv", index=False)
    print(pd.DataFrame(tab).to_string(index=False))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s[["phase", "mask", "level", "visible_order_share", "CE_gbt_paper", "CE_gbt_live", "CE_visible_mid",
                 "CE_gbt_paper_mid_rows", "CE_gbt_live_mid_rows", "CE_last", "AE_gbt_live", "AE_naive1",
                 "share_with_visible_mid", "CE_gbt_paper<visible_mid", "CE_gbt_live<visible_mid"]].to_string(index=False))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    none = s[s["mask"] == "none"]
    for j, phase in enumerate(("before_first_trade", "after_first_trade")):
        for i, (cols_, title) in enumerate(((("CE_gbt_paper_mid_rows", "CE_gbt_live_mid_rows", "CE_visible_mid", "CE_last"),
                                              "fair price (CEP), rows with a visible mid"),
                                             (("AE_gbt_live", "AE_rlm_live", "AE_naive1"), "efficiency (AE)"))):
            a = ax[i, j]
            for c, ls in zip(cols_, ("-", "-", "--", ":")):
                for m, mk in (("hide_traders", "o"), ("delete_orders", "s")):
                    d = pd.concat([none, s[s["mask"] == m]])
                    d = d[d.phase == phase].sort_values("visible_order_share")
                    if d[c].notna().any():
                        a.plot(d.visible_order_share, 100 * d[c], ls, marker=mk, ms=4,
                               label=f"{c} | {m}", color=f"C{cols_.index(c)}", alpha=1 if m == "hide_traders" else .55)
            a.set_title(f"{title}, {phase.replace('_', ' ')}"); a.grid(alpha=.3)
            a.set_ylabel("median abs % error")
            if i == 1:
                a.set_xlabel("share of orders visible")
            a.legend(fontsize=6, ncol=2)
    fig.suptitle("Simulated lab market with part of the book hidden (circles: traders hidden, squares: orders deleted; "
                 "mean of seeds)", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / "fig_masks.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
