"""Preprocess raw Ikica et al. lab data and build teammate 70-column orderbook blocks.

Reads `Data.csv` from $PAPER_REPO (or `inverse_experimental_markets-main/data/Data.csv`),
reproduces the pure-pandas preprocessing of `notebooks/eda.ipynb` plus the waiting/executed
quote decile blocks from `sim/shading_experiments/fixed_total/feature_ref/run_blocks.py`,
writes cached Feather/NPZ files under `enriched/cache/`, and records invariant checks in
`enriched/results/preprocess_check.json`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ENRICHED_DIR = Path(__file__).resolve().parent
ROOT = ENRICHED_DIR.parent
if str(ENRICHED_DIR) not in sys.path:
    sys.path.insert(0, str(ENRICHED_DIR))

from ml_workers import DYNAMIC_TREATMENTS

FEEDBACK_SETTINGS = ["Full", "BB", "Other", "Same", "None"]
PRICE_RULES = ["MMK", "Random", "First"]
MARKET_STRUCTURES = [
    "LimS", "FromStoB", "FromBtoS", "SShift",
    "MoreRounds", "LargeCE", "MoreB", "MoreS", "Regular",
]

QUANTS = np.linspace(0.0, 1.0, 11).round(1)
QUANT_SUFFIXES = [str(q).replace(".", "") for q in QUANTS]
BUYER_QUANT_COLS = [f"running_buyer_bid_quant_{s}" for s in QUANT_SUFFIXES]
SELLER_QUANT_COLS = [f"running_seller_bid_quant_{s}" for s in QUANT_SUFFIXES]
SNAPSHOT_COLS = [
    "feedback_setting", "price_rule", "market_structure",
    "ce_low_round", "ce_high_round", "ce_round", "GOT_round", "EQ_round",
    "ce_low", "ce_high", "ce", "GOT", "EQ",
]


def resolve_raw_data_path() -> Path:
    """Path of the paper's raw Data.csv."""
    paper_root = Path(os.environ.get("PAPER_REPO", ROOT / "inverse_experimental_markets-main"))
    return paper_root / "data" / "Data.csv"


def fix_misaligned(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce match_time == max(time_buyer, time_seller) on matched order pairs."""
    df_clean = df.copy()
    df_matched = df.loc[df["match_id"].notna()].copy()
    df_pairs = df_matched.reset_index().merge(
        df_matched[["treatment", "game", "round", "id", "time"]],
        left_on=["treatment", "game", "round", "match_id"],
        right_on=["treatment", "game", "round", "id"],
        suffixes=("", "_partner"),
        validate="1:1",
    )
    true_match_time = np.maximum(df_pairs["time"].to_numpy(), df_pairs["time_partner"].to_numpy())
    df_clean.loc[df_pairs["index"], "match_time"] = true_match_time
    return df_clean


def parse_treatment_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Extract feedback_setting, price_rule, and market_structure from treatment string."""
    def _match(treatment: str, candidates: list[str]) -> str:
        """First candidate contained in the treatment name, else the last one."""
        return next((item for item in candidates if item in treatment), candidates[-1])

    df_out = df.copy()
    treatments = df_out["treatment"].unique()
    df_out["feedback_setting"] = df_out["treatment"].map({t: _match(t, FEEDBACK_SETTINGS) for t in treatments})
    df_out["price_rule"] = df_out["treatment"].map({t: _match(t, PRICE_RULES) for t in treatments})
    df_out["market_structure"] = df_out["treatment"].map({t: _match(t, MARKET_STRUCTURES) for t in treatments})
    return df_out


def compute_equilibrium(df_group: pd.DataFrame) -> pd.Series:
    """Compute theoretical CE bounds, midpoint, GOT, and EQ from buyer/seller valuations."""
    buyers = (
        df_group.loc[df_group["side"] == "Buyer", ["id", "valuation"]]
        .drop_duplicates()["valuation"]
        .sort_values(ascending=False)
        .to_numpy()
    )
    sellers = (
        df_group.loc[df_group["side"] == "Seller", ["id", "valuation"]]
        .drop_duplicates()["valuation"]
        .sort_values(ascending=True)
        .to_numpy()
    )
    max_pairs = min(len(buyers), len(sellers))
    if np.any(sellers[:max_pairs] > buyers[:max_pairs]):
        eq_q = int(np.argmax(sellers[:max_pairs] > buyers[:max_pairs]))
    else:
        eq_q = max_pairs
    got = float(np.sum(buyers[:eq_q] - sellers[:eq_q])) if eq_q > 0 else 0.0
    if eq_q == 0:
        ce_low = float(buyers[0]) if len(buyers) > 0 else 0.0
        ce_high = float(sellers[0]) if len(sellers) > 0 else 0.0
    else:
        ce_low = float(sellers[eq_q - 1]) if len(buyers) == eq_q else float(max(sellers[eq_q - 1], buyers[eq_q]))
        ce_high = float(buyers[eq_q - 1]) if len(sellers) == eq_q else float(min(buyers[eq_q - 1], sellers[eq_q]))
    return pd.Series({"ce_low": ce_low, "ce_high": ce_high, "ce": 0.5 * (ce_low + ce_high), "GOT": got, "EQ": eq_q})


def compute_quantile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute running buyer/seller bid deciles per snapshot (persistent per trader)."""
    key_cols = ["treatment", "game", "round"]
    latest = df.groupby(key_cols + ["time", "id"], sort=True).last().reset_index()
    zeros = np.zeros(len(QUANTS), dtype=float)
    rows = []
    for cols, sub_df in latest.groupby(key_cols, sort=False):
        buyer_book, seller_book = {}, {}
        t_arr = sub_df["time"].to_numpy()
        side_arr = sub_df["side"].to_numpy()
        id_arr = sub_df["id"].to_numpy()
        bid_arr = sub_df["bid"].to_numpy(dtype=float)
        for i in range(len(t_arr)):
            if side_arr[i] == "Buyer":
                buyer_book[id_arr[i]] = bid_arr[i]
            else:
                seller_book[id_arr[i]] = bid_arr[i]
            if i == len(t_arr) - 1 or t_arr[i + 1] != t_arr[i]:
                b_q = np.quantile(list(buyer_book.values()), QUANTS) if buyer_book else zeros
                s_q = np.quantile(list(seller_book.values()), QUANTS) if seller_book else zeros
                rows.append((*cols, int(t_arr[i]), *b_q, *s_q))
    return pd.DataFrame(rows, columns=key_cols + ["time"] + BUYER_QUANT_COLS + SELLER_QUANT_COLS)


def build_teammate_blocks(clean_df: pd.DataFrame, snaps_df: pd.DataFrame):
    """Reconstruct canonical, waiting, and executed 22-quantile blocks per sim/run_blocks.py."""
    key_r = ["treatment", "game", "round"]
    qs = np.linspace(0.0, 1.0, 11)
    n = len(snaps_df)
    revealed = np.zeros((n, 22), dtype=np.float64)
    waiting = np.zeros((n, 22), dtype=np.float64)
    executed = np.zeros((n, 22), dtype=np.float64)
    flags = np.zeros((n, 4), dtype=np.float64)

    snap_groups = snaps_df.groupby(key_r, sort=False).indices
    raw_groups = {k: g for k, g in clean_df.groupby(key_r, sort=False)}
    snap_times = snaps_df["time"].to_numpy()

    for k, ixs in snap_groups.items():
        ixs = ixs[np.argsort(snap_times[ixs], kind="stable")]
        g = raw_groups[k]
        times = g["time"].to_numpy(float)
        match = g["match_time"].to_numpy(float)
        p = g["bid"].to_numpy(float)
        buys = g["side"].to_numpy() == "Buyer"
        qkeys = g["id"].to_numpy()

        sub_idx = np.argsort(times, kind="stable")
        valid = np.flatnonzero(np.isfinite(match) & (match >= times))
        match_idx = valid[np.argsort(match[valid], kind="stable")]

        latest_b, latest_s, done_b, done_s = {}, {}, {}, {}
        si = mi = 0
        for i in ixs:
            t = float(snap_times[i])
            while si < len(sub_idx) and times[sub_idx[si]] <= t:
                j = int(sub_idx[si])
                (latest_b if buys[j] else latest_s)[qkeys[j]] = (p[j], match[j])
                si += 1
            while mi < len(match_idx) and match[match_idx[mi]] <= t:
                j = int(match_idx[mi])
                (done_b if buys[j] else done_s)[qkeys[j]] = p[j]
                mi += 1

            bb = [r[0] for r in latest_b.values()]
            ss = [r[0] for r in latest_s.values()]
            wb = [r[0] for r in latest_b.values() if not (np.isfinite(r[1]) and r[1] <= t)]
            ws = [r[0] for r in latest_s.values() if not (np.isfinite(r[1]) and r[1] <= t)]
            eb = list(done_b.values())
            es = list(done_s.values())

            for out, a, b in ((revealed, bb, ss), (waiting, wb, ws), (executed, eb, es)):
                if a:
                    out[i, :11] = np.quantile(a, qs)
                if b:
                    out[i, 11:] = np.quantile(b, qs)
            flags[i] = [float(bool(wb)), float(bool(ws)), float(bool(eb)), float(bool(es))]

    return revealed, waiting, executed, flags


def main() -> None:
    """Clean the Ikica data and build snapshots and feature blocks."""
    raw_path = resolve_raw_data_path()
    ikica_raw = pd.read_csv(raw_path)

    ikica_clean = ikica_raw.drop_duplicates().reset_index(drop=True)
    ikica_clean = fix_misaligned(ikica_clean)
    ikica_clean = parse_treatment_metadata(ikica_clean)

    eq_per_round = (
        ikica_clean.groupby(["treatment", "game", "round"], sort=False)
        .apply(compute_equilibrium)
        .rename(columns={c: f"{c}_round" for c in ["ce_low", "ce_high", "ce", "GOT", "EQ"]})
        .reset_index()
    )
    ikica_clean["_regime"] = np.where(
        ikica_clean["treatment"].isin(DYNAMIC_TREATMENTS) & (ikica_clean["round"] >= 6), 1, 0
    )
    game_eq = (
        ikica_clean.groupby(["treatment", "game", "_regime"], sort=False)
        .apply(compute_equilibrium)
        .reset_index()
    )
    n_rows = len(ikica_clean)
    ikica_clean = ikica_clean.merge(eq_per_round, on=["treatment", "game", "round"], how="left")
    ikica_clean = ikica_clean.merge(game_eq, on=["treatment", "game", "_regime"], how="left").drop(columns=["_regime"])
    assert len(ikica_clean) == n_rows

    key_t = ["treatment", "game", "round", "time"]
    key_r = ["treatment", "game", "round"]
    ikica_snapshots = (
        ikica_clean.groupby(key_t, sort=False)[SNAPSHOT_COLS]
        .first()
        .reset_index()
        .sort_values(key_t)
        .reset_index(drop=True)
    )
    ikica_snapshots = ikica_snapshots.merge(compute_quantile(ikica_clean), on=key_t, how="left")

    deals_price = (
        ikica_clean.loc[ikica_clean["status"] == "Accepted"]
        .assign(time=lambda d: d["match_time"].astype(int))
        .groupby(key_t)["price"].median().rename("realized_price")
    )
    ikica_snapshots = ikica_snapshots.merge(deals_price, on=key_t, how="left")
    ikica_snapshots["realized_price"] = ikica_snapshots.groupby(key_r)["realized_price"].ffill().fillna(0.0)

    matched = ikica_clean.loc[ikica_clean["match_time"].notna()]
    deals_t = (
        matched.loc[matched["side"] == "Buyer"]
        .assign(time=lambda d: d["match_time"].astype(int))
        .groupby(key_t).size().rename("deals_t")
    )
    ikica_snapshots = ikica_snapshots.merge(deals_t, on=key_t, how="left")
    ikica_snapshots["n_unique_deals_round"] = (
        ikica_snapshots.groupby(key_r)["deals_t"].transform(lambda s: s.fillna(0).cumsum()).astype(int)
    )
    ikica_snapshots = ikica_snapshots.drop(columns=["deals_t"])

    realized_got = (
        matched.assign(sv=lambda d: np.where(d["side"] == "Buyer", d["valuation"], -d["valuation"]))
        .groupby(key_r)["sv"].sum().rename("realized_got")
    )
    ikica_snapshots = ikica_snapshots.merge(realized_got, on=key_r, how="left")
    ikica_snapshots["realized_got"] = ikica_snapshots["realized_got"].fillna(0.0)
    ikica_snapshots["allocative_efficiency_round"] = (ikica_snapshots["realized_got"] / ikica_snapshots["GOT_round"]).fillna(0.0)

    assert len(ikica_clean) == 86381, f"Expected 86381 clean rows, got {len(ikica_clean)}"
    assert len(ikica_snapshots) == 54607, f"Expected 54607 snapshots, got {len(ikica_snapshots)}"
    check_cols = BUYER_QUANT_COLS + SELLER_QUANT_COLS + [
        "ce_round", "allocative_efficiency_round", "realized_price", "n_unique_deals_round",
    ]
    assert ikica_snapshots[check_cols].isna().sum().sum() == 0
    assert not (ikica_snapshots.groupby(key_r)["n_unique_deals_round"].diff().dropna() < 0).any()
    assert len(ikica_snapshots[(ikica_snapshots["n_unique_deals_round"] == 0) & (ikica_snapshots["realized_price"] > 0)]) == 0

    rev_raw, wait_raw, exec_raw, flags_raw = build_teammate_blocks(ikica_clean, ikica_snapshots)
    qcols = BUYER_QUANT_COLS + SELLER_QUANT_COLS
    canon_diff = float(np.max(np.abs(rev_raw - ikica_snapshots[qcols].to_numpy(float))))
    assert canon_diff < 1e-9, f"Canonical parity mismatch: {canon_diff}"

    cache_dir = ENRICHED_DIR / "cache"
    res_dir = ENRICHED_DIR / "results"
    cache_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    ikica_clean.to_feather(cache_dir / "ikica_clean.ft")
    ikica_snapshots.to_feather(cache_dir / "ikica_snapshots.ft")
    np.savez(cache_dir / "ikica_teammate_blocks.npz", revealed=rev_raw, waiting=wait_raw, executed=exec_raw, flags=flags_raw)

    static_mask = (~ikica_snapshots["treatment"].isin(DYNAMIC_TREATMENTS)) & (ikica_snapshots["round"] <= 5) & (ikica_snapshots["time"] <= 120)
    summary = {
        "raw_rows": int(len(ikica_raw)),
        "clean_rows": int(len(ikica_clean)),
        "snapshot_rows": int(len(ikica_snapshots)),
        "static_subset_rows": int(static_mask.sum()),
        "canonical_max_abs_diff": canon_diff,
    }
    (res_dir / "preprocess_check.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Preprocess complete: clean={len(ikica_clean)}, snaps={len(ikica_snapshots)}, canon_diff={canon_diff:.2e}")


if __name__ == "__main__":
    main()
