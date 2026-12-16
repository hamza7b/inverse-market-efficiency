"""Waiting and executed orders as separate feature blocks.

Feature blocks (22 numbers each: 11 quantiles of buyer quotes, 11 of seller quotes):
  running   the paper's features: every trader's latest quote, kept after they trade
  live      waiting orders only: a trader is removed from the time of their trade
  executed  latest quotes of traders who have already traded (running minus live)
Feature sets compared: paper (= running, checked), live, running, live+running,
live+executed (the two disjoint blocks: waiting vs executed).

Part A (Ikica lab, held-out error): same rows, targets, models and 5-fold split by
market as retrain_eval.py. Only the feature columns change.

Part B (Lin et al. 2020 transfer): fit on all of Ikica (as lin_eval.py), predict
on Lin, report median absolute percentage error with lin_eval's own code.
Lin's waiting book is approximate: FILLED orders leave at match_time (exact), but
CANCELLED orders have no cancel time. Main rule ("next"): a cancelled order leaves
when the same player posts their next order (if none, it stays to the end).
Sensitivity ("fill"): cancelled orders never leave.

Row normalization (paper's normalize_feats: row median and 35-65% spread) is taken
over all columns of the set, so for two blocks over 44 numbers.

Run (from ML/):
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. \
  ~/venvs/inverse-markets/bin/python retrain_blocks.py
Output: lab/results/blocks_summary.json, blocks_table.csv, blocks_cache/
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import lin_eval as le
from live_features import build, load, KEYS
from polymarket_converter import BUY_COLS, SELL_COLS, QUANTS
from retrain_eval import prep, fold_ids, predict, ape, buckets, N_FOLDS

OUT = Path("lab/results")
CACHE = OUT / "blocks_cache"
RUN_COLS = BUY_COLS + SELL_COLS


def _q(v):
    """Deciles of the values; zeros if there are none."""
    return np.quantile(v, QUANTS) if len(v) else np.zeros(len(QUANTS))


def renamed(df, prefix):
    """Block columns renamed from running_* to <prefix>_*."""
    return df[RUN_COLS].rename(columns=lambda c: c.replace("running_", prefix + "_", 1))


# ---------------------------------------------------------------- Ikica blocks
def ikica_executed():
    """Latest quotes of traders who have traded by time t (same loop as live_features.recompute)."""
    f = CACHE / "ikica_executed.ft"
    if f.exists():
        return pd.read_feather(f)
    orders, tad = load()
    latest = orders.groupby(KEYS + ["time", "id"], sort=False).last().reset_index()
    trade_t = orders.dropna(subset=["match_time"]).groupby(KEYS + ["id"])["match_time"].min()
    feats = np.zeros((len(tad), 22))
    tad_idx = tad.groupby(KEYS).indices
    for key, g in latest.groupby(KEYS, sort=False):
        if key not in tad_idx:
            continue
        rows = tad_idx[key]
        times = tad["time"].to_numpy()[rows]
        g = g.sort_values("time", kind="stable")
        o_t, o_id = g["time"].to_numpy(), g["id"].to_numpy()
        o_side, o_bid = g["side"].to_numpy(), g["bid"].to_numpy(float)
        traded = trade_t.get(key, pd.Series(dtype=float))
        book, j = {}, 0
        for r, t in sorted(zip(rows, times), key=lambda x: x[1]):
            while j < len(o_t) and o_t[j] <= t:
                book[o_id[j]] = (o_side[j], o_bid[j])
                j += 1
            ids = [i for i in book if traded.get(i, np.inf) <= t]
            feats[r] = np.r_[_q([book[i][1] for i in ids if book[i][0] == "Buyer"]),
                             _q([book[i][1] for i in ids if book[i][0] == "Seller"])]
    out = tad.copy()
    out[RUN_COLS] = feats
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_feather(f)
    return out


def ikica_sets():
    """Feature sets on the training lab, plus the largest rebuild difference from the paper's."""
    _, tad = load()
    paper = prep(tad)
    blocks = {"running": prep(build("running")), "live": prep(build("live")),
              "executed": prep(ikica_executed())}
    for b in blocks.values():
        assert (b[KEYS + ["time"]].to_numpy() == paper[KEYS + ["time"]].to_numpy()).all()
    assert feat_cols(paper) == le.feature_cols(paper) == RUN_COLS
    diff = np.abs(blocks["running"][RUN_COLS].to_numpy() - paper[RUN_COLS].to_numpy()).max()
    base = paper.drop(columns=RUN_COLS)
    sets = {
        "paper": paper,
        "live": pd.concat([base, renamed(blocks["live"], "live")], axis=1),
        "running": pd.concat([base, renamed(blocks["running"], "run")], axis=1),
        "live+running": pd.concat([base, renamed(blocks["live"], "live"),
                                   renamed(blocks["running"], "run")], axis=1),
        "live+executed": pd.concat([base, renamed(blocks["live"], "live"),
                                    renamed(blocks["executed"], "exec")], axis=1),
    }
    return sets, float(diff)


def feat_cols(d):
    """Names of the order-book quantile columns in a feature set."""
    return [c for c in d.columns if c.split("_")[0] in ("running", "live", "run", "exec")
            and "_bid_quant_" in c]


# ---------------------------------------------------------------- Part A
def cv_lab(d):
    """Cross-validate the paper's models by market on one feature set; errors by bucket."""
    feats = feat_cols(d)
    folds = fold_ids(d)
    preds = []
    for k in range(N_FOLDS):
        np.random.seed(1)
        tr, te = d[folds != k], d[folds == k]
        p = predict(te, feats, le.fit_full_ikica_models(tr, feats))
        p["ae_target"] = te["allocative_efficiency_round"].to_numpy()
        p["ce_target"] = te["ce_round"].to_numpy()
        p[["round", "n_unique_deals_round"]] = te[["round", "n_unique_deals_round"]].to_numpy()
        preds.append(p)
    p = pd.concat(preds)
    res = {}
    for m, tgt in (("ae_ob_rlm", "ae_target"), ("ae_gbt", "ae_target"),
                   ("cep_gbt", "ce_target"), ("cep_cemh", "ce_target")):
        res[m] = buckets(p.assign(e=ape(p[m].astype(float).to_numpy(),
                                        p[tgt].astype(float).to_numpy())), "e")
    return res


# ---------------------------------------------------------------- Lin blocks
def lin_orders():
    """Load the Lin et al. orders and work out when each one leaves the waiting book."""
    ob = pd.read_csv(le.LIN_DIR / "Lin_orderBook_processed.csv")
    ob = ob.dropna(subset=["bid"]).copy()
    ob["side"] = ob["side"].str.lower()
    # cancel time for rule "next": the same player's next order in the round (ms), from all orders
    ob["_row"] = np.arange(len(ob))
    s = ob.sort_values(["treatment", "round", "id", "time", "_row"], kind="stable")
    s["next_t"] = s.groupby(["treatment", "round", "id"])["time"].shift(-1)
    ob["next_t"] = s["next_t"].reindex(ob.index)
    ob["time"] = (ob["time"] // 1000).astype(int)
    ob = ob[(ob["time"] >= 0) & (ob["time"] <= 120)].copy()
    ob["key"] = ob["id"].astype(int) * 100 + ob["unit"].fillna(0).astype(int)
    filled = ob["status"].isin({"FILLED", "FILLED, MARKET ORDER"})
    inf = np.inf
    ob["fill_s"] = np.where(filled, ob["match_time"] // 1000, inf)
    canc = ob["status"].eq("CANCELLED")
    ob["leave_fill"] = ob["fill_s"]
    ob["leave_next"] = np.where(canc, (ob["next_t"] // 1000).fillna(inf), ob["fill_s"])
    return ob


def lin_blocks():
    """Build running, waiting and executed quantile blocks for the Lin data, cached."""
    f = CACHE / "lin_blocks.ft"
    if f.exists():
        return pd.read_feather(f)
    lin = le.assemble_lin_dataset()  # cached paper rows, features and targets
    ob = lin_orders()
    kinds = ("running", "live_next", "live_fill", "executed")
    out = {k: np.zeros((len(lin), 22)) for k in kinds}
    idx = lin.groupby(["treatment", "round"]).indices
    t_all = lin["time"].to_numpy()
    for (tr, rd), g in ob.groupby(["treatment", "round"], sort=False):
        if (tr, rd) not in idx:
            continue
        rows = idx[(tr, rd)]
        g = g.sort_values("time", kind="stable")  # file order within a second, as the repo
        o_t, key = g["time"].to_numpy(), g["key"].to_numpy()
        side, bid = g["side"].to_numpy(), g["bid"].to_numpy(float)
        lf, ln, fs = g["leave_fill"].to_numpy(), g["leave_next"].to_numpy(), g["fill_s"].to_numpy()
        book, execd, j = {}, [], 0
        for r in sorted(rows, key=lambda r: t_all[r]):
            t = t_all[r]
            while j < len(o_t) and o_t[j] <= t:
                book[key[j]] = j
                if fs[j] < np.inf:
                    execd.append(j)
                j += 1
            ent = list(book.values())
            sel = {"running": ent,
                   "live_fill": [e for e in ent if lf[e] > t],
                   "live_next": [e for e in ent if ln[e] > t],
                   "executed": [e for e in execd if fs[e] <= t]}
            for k in kinds:
                out[k][r] = np.r_[_q([bid[e] for e in sel[k] if side[e] == "buyer"]),
                                  _q([bid[e] for e in sel[k] if side[e] == "seller"])]
    res = lin.drop(columns=RUN_COLS).copy()
    for k in kinds:
        res[[c.replace("running_", k + "__", 1) for c in RUN_COLS]] = out[k]
    CACHE.mkdir(parents=True, exist_ok=True)
    res.to_feather(f)
    return res


def lin_block(lb, kind, prefix):
    """Select one Lin block and rename its columns to match the training prefix."""
    cols = [c.replace("running_", kind + "__", 1) for c in RUN_COLS]
    return lb[cols].set_axis([c.replace("running_", prefix + "_", 1) for c in RUN_COLS], axis=1)


def lin_sets(lb, paper_lin):
    """Assemble the Lin feature sets that mirror the training-lab sets."""
    base = lb[[c for c in lb.columns if "__" not in c]]
    L = lambda kind: lin_block(lb, kind, "live")
    return {
        "paper": paper_lin,
        "live": pd.concat([base, L("live_next")], axis=1),
        "running": pd.concat([base, lin_block(lb, "running", "run")], axis=1),
        "live+running": pd.concat([base, L("live_next"), lin_block(lb, "running", "run")], axis=1),
        "live+executed": pd.concat([base, L("live_next"), lin_block(lb, "executed", "exec")], axis=1),
        "live[fill]": pd.concat([base, L("live_fill")], axis=1),
        "live[fill]+running": pd.concat([base, L("live_fill"), lin_block(lb, "running", "run")], axis=1),
        "live[fill]+executed": pd.concat([base, L("live_fill"), lin_block(lb, "executed", "exec")], axis=1),
    }


# ---------------------------------------------------------------- main
def main():
    """Run the lab cross-validation and the Lin transfer for every feature set; save tables."""
    OUT.mkdir(exist_ok=True)
    summary = {"notes": {}}
    t0 = time.time()
    sets, diff = ikica_sets()
    summary["notes"]["ikica_rebuilt_running_vs_shipped_max_abs_diff"] = diff
    print(f"Ikica sets ready ({time.time() - t0:.0f} s); running vs shipped max diff {diff:g}", flush=True)

    summary["lab_cv"] = {}
    for name, d in sets.items():
        if name == "running" and diff == 0:
            summary["lab_cv"][name] = summary["lab_cv"]["paper"]
            continue
        t0 = time.time()
        summary["lab_cv"][name] = cv_lab(d)
        print(f"lab CV {name}: {len(feat_cols(d))} features, {time.time() - t0:.0f} s", flush=True)
        (OUT / "blocks_summary.json").write_text(json.dumps(summary, indent=2))

    t0 = time.time()
    lb = lin_blocks()
    paper_lin = le.assemble_lin_dataset()
    rd = np.abs(lin_block(lb, "running", "running").to_numpy() - paper_lin[RUN_COLS].to_numpy()).max()
    summary["notes"]["lin_rebuilt_running_vs_paper_max_abs_diff"] = float(rd)
    print(f"Lin blocks ready ({time.time() - t0:.0f} s); running vs paper max diff {rd:g}", flush=True)

    summary["lin_transfer"] = {}
    fitted = {}
    for name, ld in lin_sets(lb, paper_lin).items():
        ik_name = name.replace("[fill]", "")
        d = sets[ik_name]
        feats = feat_cols(d)
        assert feats == feat_cols(ld), name
        if ik_name not in fitted:
            np.random.seed(1)
            fitted[ik_name] = le.fit_full_ikica_models(d, feats)
        rlm, cemh, gcep, gae = le.predict_on_lin(ld, feats, *fitted[ik_name])
        summary["lin_transfer"][name] = {
            "ob_rlm_ae": le.bucket_summary(rlm, "ae_ape_ob_rlm"),
            "gbt_ae": le.bucket_summary(gae, "ae_ape_gbt"),
            "gbt_cep": le.bucket_summary(gcep, "ce_ape_gbt"),
            "cemh_cep": le.bucket_summary(cemh, "ce_ape_cemh"),
        }
        print(f"Lin {name}: GBT CEP median APE {summary['lin_transfer'][name]['gbt_cep']['median_ape_overall']:.4f}",
              flush=True)
        (OUT / "blocks_summary.json").write_text(json.dumps(summary, indent=2))

    rows = []
    for name, r in summary["lab_cv"].items():
        rows.append({"data": "ikica_cv", "features": name,
                     **{m: r[m]["overall"] for m in ("ae_ob_rlm", "ae_gbt", "cep_gbt", "cep_cemh")}})
    for name, r in summary["lin_transfer"].items():
        rows.append({"data": "lin_transfer", "features": name,
                     "ae_ob_rlm": r["ob_rlm_ae"]["median_ape_overall"],
                     "ae_gbt": r["gbt_ae"]["median_ape_overall"],
                     "cep_gbt": r["gbt_cep"]["median_ape_overall"],
                     "cep_cemh": r["cemh_cep"]["median_ape_overall"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "blocks_table.csv", index=False)
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
