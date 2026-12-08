"""Small helpers the simulator needs (extracted so this repo is self-contained).

Needs the paper's repo on PYTHONPATH (see README): data_helpers and scripts/lin_eval.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import lin_eval as le
from data_helpers.preprocessors.scalers import denormalize_feats, normalize_feats

_LOCAL_PREP = Path("inverse_experimental_markets-main/data/preprocessed")
PREP = _LOCAL_PREP if _LOCAL_PREP.exists() else (
    Path(__file__).resolve().parent.parent / "inverse_experimental_markets" / "data" / "preprocessed"
)
CACHE = Path("live_features_cache")
KEYS = ["treatment", "game", "round"]

QUANTS = np.linspace(0, 1, 11).round(1)
QUANT_SUFFIX = [str(q).replace(".", "") for q in QUANTS]
BUY_COLS = [f"running_buyer_bid_quant_{s}" for s in QUANT_SUFFIX]
SELL_COLS = [f"running_seller_bid_quant_{s}" for s in QUANT_SUFFIX]


def _quants(values):
    if len(values) == 0:
        return np.zeros(len(QUANTS))  # same fallback as the paper's calc_quantile_feats
    return np.quantile(values, QUANTS)


def recompute(orders, tad, kind):
    """22 order-book features per (treatment, game, round, time) row of tad.
    kind = "running": paper features (a trader stays in the book after trading).
    kind = "live": waiting offers only (a trader leaves the book once they trade)."""
    # As the repo does: within one second, keep each trader's last record.
    latest = orders.groupby(KEYS + ["time", "id"], sort=False).last().reset_index()
    trade_t = (orders.dropna(subset=["match_time"])
               .groupby(KEYS + ["id"])["match_time"].min())
    feats = np.zeros((len(tad), 22))
    tad_idx = tad.reset_index(drop=True).groupby(KEYS).indices
    for key, g in latest.groupby(KEYS, sort=False):
        if key not in tad_idx:
            continue
        rows = tad_idx[key]
        times = tad["time"].to_numpy()[rows]
        g = g.sort_values("time", kind="stable")
        o_t, o_id = g["time"].to_numpy(), g["id"].to_numpy()
        o_side, o_bid = g["side"].to_numpy(), g["bid"].to_numpy(float)
        traded = trade_t.get(key, pd.Series(dtype=float))
        book = {}  # id -> (side, bid)
        j = 0
        for r, t in sorted(zip(rows, times), key=lambda x: x[1]):
            while j < len(o_t) and o_t[j] <= t:
                book[o_id[j]] = (o_side[j], o_bid[j])
                j += 1
            ids = [i for i in book if kind == "running" or not (traded.get(i, np.inf) <= t)]
            b = [book[i][1] for i in ids if book[i][0] == "Buyer"]
            s = [book[i][1] for i in ids if book[i][0] == "Seller"]
            feats[r] = np.r_[_quants(b), _quants(s)]
    return feats




def load():
    orders = pd.read_feather(PREP / "original_df.ft")
    tad = pd.read_feather(PREP / "time_aggregate_dataset.ft").reset_index(drop=True)
    return orders, tad


def build(kind):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"ikica_{kind}.ft"
    if f.exists():
        return pd.read_feather(f)
    orders, tad = load()
    out = tad.copy()
    out[BUY_COLS + SELL_COLS] = recompute(orders, tad, kind)
    out.to_feather(f)
    return out


def prep(d):
    d = d[~d["treatment"].isin(le.DYNAMIC_TREATMENTS)]
    return d.query("round <= 5 and time <= 120").reset_index(drop=True)


def predict(te, feats, models):
    rlm_per_round, cemh_per_nd, gbt_cep, gbt_ae = models
    Xn, med, iqr = normalize_feats(te[feats].to_numpy(float), le.MIN_Q, le.MAX_Q)
    p = pd.DataFrame(index=te.index)
    p["ae_ob_rlm"] = np.nan
    for rd, mdl in rlm_per_round.items():
        sel = (te["round"] == rd).to_numpy()
        if sel.any():
            p.loc[sel, "ae_ob_rlm"] = np.clip(mdl.predict(pd.DataFrame(Xn[sel], columns=feats)).to_numpy(), 0, 1)
    p["ae_gbt"] = np.clip(gbt_ae.predict(Xn), 0, 1)
    p["cep_gbt"] = denormalize_feats(gbt_cep.predict(Xn)[:, None], med, iqr).squeeze()
    p["cep_cemh"] = np.nan
    for nd, mdl in cemh_per_nd.items():
        sel = (te["n_unique_deals_round"] == nd).to_numpy() & te["realized_price"].notna().to_numpy()
        if sel.any():
            p.loc[sel, "cep_cemh"] = mdl.predict(te.loc[sel, ["realized_price"]]).to_numpy()
    return p


def ape(pred, tgt):
    return np.where(tgt > 0, np.abs(pred - tgt) / tgt, np.nan)


def ape_paper(pred, tgt):
    """Paper Eq. (9) APE: when target == 0 (e.g. 0-trade AE), denominator is |pred| if pred != 0 else 1.0."""
    pred_arr = np.asarray(pred, dtype=float)
    tgt_clamped = np.maximum(np.asarray(tgt, dtype=float), 0.0)
    denom = np.where(tgt_clamped == 0.0, np.where(pred_arr == 0.0, 1.0, np.abs(pred_arr)), tgt_clamped)
    valid = np.isfinite(pred_arr) & np.isfinite(tgt_clamped)
    return np.where(valid, np.abs(tgt_clamped - pred_arr) / denom, np.nan)

