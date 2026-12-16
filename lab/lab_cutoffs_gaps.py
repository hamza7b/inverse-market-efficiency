"""(1) Lab price error before / after k deals, k = 1, 2, 3 (saved held-out predictions).
(2) Reference price minus median midpoint (lab, Lin, Kalshi), for the cross-market table of the report.
Median midpoint = (median buyer quote + median seller quote) / 2, two-sided snapshots only.
Output: lab/results/cutoffs_deals.csv, reference_gaps.csv
"""
import numpy as np
import pandas as pd
from live_features import build
from retrain_eval import prep, ape
from polymarket_converter import BUY_COLS, SELL_COLS

# ---- cutoffs
rows = []
for kind, label in (("running", "paper features"), ("live", "waiting only")):
    p = pd.read_feather(f"lab/results/cv_pred_{kind}.ft")
    nd = p.n_unique_deals_round.astype(float).to_numpy()
    tgt = p.ce_target.astype(float).to_numpy()
    models = [("cep_gbt", label)] + ([("cep_cemh", "trade prices only (CEMH)")] if kind == "running" else [])
    for m, name in models:
        e = ape(p[m].astype(float).to_numpy(), tgt)
        for k in (1, 2, 3):
            for side, s in (("fewer than k", nd < k), ("k or more", nd >= k)):
                rows.append(dict(k=k, side=side, model=name, snapshots=int((s & np.isfinite(e)).sum()),
                                 median_ape_pct=100 * np.nanmedian(e[s]) if np.isfinite(e[s]).any() else np.nan))
cut = pd.DataFrame(rows)
cut.to_csv("lab/results/cutoffs_deals.csv", index=False)
print(cut.round(2).to_string(index=False))

# ---- gaps
def mid_of(d, buy, sell):
    """Midpoint of the chosen bid and ask columns; NaN if a side is empty."""
    b, s = d[buy].to_numpy(float), d[sell].to_numpy(float)
    return np.where((b > 0) & (s > 0), (b + s) / 2, np.nan)

out = []
def add(data, book, ref, mid, unit):
    """Append the gap between reference price and midpoint for one dataset."""
    ok = np.isfinite(mid) & np.isfinite(ref) & (ref > 0)
    gap, rel = ref[ok] - mid[ok], 100 * (ref[ok] - mid[ok]) / ref[ok]
    out.append(dict(data=data, book=book, snapshots=int(ok.sum()), median_gap=np.median(gap), unit=unit,
                    median_gap_pct=np.median(rel), share_positive_pct=100 * np.mean(gap > 0)))

b5, s5 = BUY_COLS[5], SELL_COLS[5]
for kind, label in (("running", "paper"), ("live", "waiting only")):
    d = prep(build(kind))
    add("lab (Ikica)", label, d.ce_round.to_numpy(float), mid_of(d, b5, s5), "price units")
lin = pd.read_feather("lab/results/blocks_cache/lin_blocks.ft")
for kind, label in (("running", "paper"), ("live_next", "waiting only")):
    add("Lin et al.", label, lin.ce_round.to_numpy(float),
        mid_of(lin, b5.replace("running_", kind + "__"), s5.replace("running_", kind + "__")), "price units")

# Kalshi: the outcome is 0 or 1, so the MEAN of outcome - midpoint, bootstrap over markets
pan = pd.read_parquet("kalshi/results/models_eval/panel_features.parquet")
pan = pan[pan.mid.notna()]
rng = np.random.default_rng(0)
for tag, label in (("k10", "waiting, best 10 levels"), ("kall", "waiting, all levels"), (None, "best bid and ask")):
    mm = pan.mid.to_numpy() * 100 if tag is None else mid_of(pan, f"{tag}__{b5}", f"{tag}__{s5}")
    g = pd.DataFrame({"t": pan.ticker, "v": pan.y * 100 - mm}).dropna().groupby("t").v.agg(["sum", "count"])
    d = rng.integers(0, len(g), (1000, len(g)))
    boot = g["sum"].to_numpy()[d].sum(1) / g["count"].to_numpy()[d].sum(1)
    out.append(dict(data="Kalshi (mean, not median)", book=label, snapshots=int(g["count"].sum()),
                    median_gap=g["sum"].sum() / g["count"].sum(), unit="cents",
                    lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5)))
out = pd.DataFrame(out)
out.to_csv("lab/results/reference_gaps.csv", index=False)
print(out.round(3).to_string(index=False))
