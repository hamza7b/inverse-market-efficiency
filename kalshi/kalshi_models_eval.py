"""Score price predictors against the KXBTC15M outcome, minute by minute, on recorded books.

Predictors at minute k = 1..14 (state at the end of second 60k-1 of the market):
  mid          midpoint of the recorded book
  option       N(d) from Coinbase spot (per second), strike, time left, trailing 60-min volatility
  lab_paper    paper's CEP GBT trained on the Ikica lab, applied to the Kalshi book
  lab_live     the same retrained on waiting-only lab features
  k_*          trained on Kalshi with the outcome as label, split by MARKET:
    k_mid_recal    logistic on logit(mid) only (control: recalibration without the book)
    k_logit_book   L2 logistic on the 44 book quantiles + minute (no mid)
    k_logit_mid    logit(mid) kept as a fixed offset + L2 logistic on the book shape
                   (quantiles - mid). Penalty (constant included) picked inside the
                   training markets; a very strong one gives back the mid. PRIMARY test.
    k_gbt_book     boosted trees on the 44 book quantiles + minute
    k_gbt_mid      same, starting from logit(mid), on the book shape
44 features = 22 for waiting orders (the book) + 22 for executed orders (trade prices since
open, split by taker side). Suffix _size = quantiles weighted by contracts over the whole
book / tape instead of one trader per price level.

Run from the repo root:
  PYTHONPATH=inverse_experimental_markets-main:inverse_experimental_markets-main/scripts:. \
  ~/venvs/inverse-markets/bin/python kalshi_models_eval.py [panel|fit|score|all]
Output: kalshi/results/models_eval/
"""
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.stats import norm

import kalshi_apply_models as ka
from kalshi_converter import convert_market
from kalshi_load import read_polls, yes_book
from kalshi_minute_eval import ci, logit, scores
from polymarket_converter import BUY_COLS, SELL_COLS, counts, quantiles
from polymarket_converter import QUANTS

BOOKS = Path("kalshi_books/KXBTC15M")
TRADES = Path("kalshi_trades/KXBTC15M")
OUT = Path("kalshi/results/models_eval")
MINUTES = list(range(1, 15))
PARTIAL = {"KXBTC15M-26DEC090730-30", "KXBTC15M-26DEC090815-15",
           "KXBTC15M-26DEC071315-15", "KXBTC15M-26DEC071045-45"}
MIN_POLLS = 800
MAX_STALE_MS = 5000
MAX_SPREAD = 0.10
VOL_WINDOW, VOL_MIN = 60, 15       # 1-minute returns used for sigma
COLS = BUY_COLS + SELL_COLS        # names the lab models were fitted with
B, SEED = 1000, 0
N_FOLDS, N_REPEATS = 10, 5
LAMBDAS = [3, 10, 30, 100, 300, 1000, 3000, 1e4, 1e5, 1e7]   # 1e7: all weights ~ 0
BLOCK = 100.0                      # contracts per unit in the size-weighted variant


# ---------------------------------------------------------------- panel
def load_spot():
    """Recorded spot mid prices as (times in ms, prices)."""
    rows = []
    for f in sorted(glob.glob(str(BOOKS / "spot_*.jsonl"))):
        if Path(f).name.startswith("._"):
            continue
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append((r["t"], (r["bid"] + r["ask"]) / 2))
    s = pd.DataFrame(rows, columns=["t", "p"]).drop_duplicates("t").sort_values("t")
    return s.t.to_numpy(), s.p.to_numpy()


def spot_at(st, sp, t_ms):
    """Latest spot price at time t_ms, or NaN if too old."""
    i = np.searchsorted(st, t_ms, side="right") - 1
    return sp[i] if i >= 0 and t_ms - st[i] <= MAX_STALE_MS else np.nan


def q_level(prices, sizes, size_weighted):
    """Quantile features of one book side, counting levels or size blocks."""
    n = counts(sizes, "block" if size_weighted else "level", BLOCK)
    return quantiles(dict(zip(prices, n)))


def q_trades(px, size, size_weighted):
    """Quantiles of executed prices: one unit per trade, or per BLOCK contracts."""
    if len(px) == 0:
        return np.zeros(11)
    if not size_weighted:
        return np.quantile(px, QUANTS)
    u, inv = np.unique(px, return_inverse=True)
    tot = np.bincount(inv, weights=size)
    return quantiles(dict(zip(u, np.maximum(1, np.round(tot / BLOCK)).astype(int))))


def build_panel():
    """Features and outcome for each recorded market and minute; returns (panel, info)."""
    metas = {}
    for line in open(BOOKS / "markets.jsonl"):
        m = json.loads(line)
        metas[m["ticker"]] = m
    res = {}
    for line in open(BOOKS / "results.jsonl"):
        r = json.loads(line)
        res[r["ticker"]] = r
    st, sp = load_spot()
    # 1-minute spot grid for the trailing volatility
    grid = np.arange((st[0] // 60000 + 1) * 60000, st[-1] + 1, 60000)
    gp = pd.Series([spot_at(st, sp, t) for t in grid], index=grid)
    sig = np.log(gp).diff().rolling(VOL_WINDOW, min_periods=VOL_MIN).std()

    rows, dropped, proxy, checked = [], {}, [], False
    for t, meta in sorted(metas.items(), key=lambda kv: kv[1]["open_time"]):
        r = res.get(t)
        if t in PARTIAL:
            dropped[t] = "listed partial"; continue
        if r is None or r.get("result") not in ("yes", "no"):
            dropped[t] = "no result"; continue
        polls = read_polls(BOOKS / f"{t}.jsonl.gz")
        if len(polls) < MIN_POLLS:
            dropped[t] = f"{len(polls)} polls"; continue
        poll_t = np.array([p["t"] for p in polls])
        o = int(pd.Timestamp(meta["open_time"]).timestamp() * 1000)
        K = float(meta.get("floor_strike") or r["floor_strike"])
        y = int(r["result"] == "yes")
        last60 = [spot_at(st, sp, o + 900000 - 1000 * j) for j in range(60)]
        if np.isfinite(last60).all():
            proxy.append(int(np.mean(last60) >= K) == y)

        tr = pd.read_parquet(TRADES / f"{t}.parquet")
        tr_ms = ((tr.ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy()
        px, sz = tr.yes_price.to_numpy() * 100, tr["size"].to_numpy()
        buy_taker = (tr.taker_side == "yes").to_numpy()

        for k in MINUTES:
            T = o + 60000 * k
            i = np.searchsorted(poll_t, T, side="right") - 1
            if i < 0 or poll_t[i] < o or T - poll_t[i] > MAX_STALE_MS:
                continue
            bp, bs, ap, as_ = yes_book(polls[i])
            two_sided = len(bp) > 0 and len(ap) > 0
            spread = ap[0] - bp[0] if two_sided else np.nan
            row = dict(ticker=t, minute=k, open_ms=o, y=y, K=K, spread=spread,
                       mid=(ap[0] + bp[0]) / 2 if two_sided and spread <= MAX_SPREAD else np.nan,
                       bid=bp[0] if len(bp) else np.nan, ask=ap[0] if len(ap) else np.nan)
            n = np.searchsorted(tr_ms, T, side="left")
            row["n_trades"] = int(n)
            row["last_trade"] = px[n - 1] if n else np.nan
            # option value
            S, sg = spot_at(st, sp, T), sig.get(T // 60000 * 60000, np.nan)
            tau_eff = (15 - k) - 2 / 3
            row.update(S=S, sigma_1m=sg, tau_eff=tau_eff,
                       option=norm.cdf(np.log(S / K) / (sg * np.sqrt(tau_eff))) if np.isfinite(S * sg) else np.nan)
            # features (cents)
            for tag, depth in (("k10", 10), ("kall", None)):
                f = np.r_[q_level(bp[:depth] * 100, bs[:depth], False), q_level(ap[:depth] * 100, as_[:depth], False)]
                row.update({f"{tag}__{c}": v for c, v in zip(COLS, f)})
            f = np.r_[q_level(bp * 100, bs, True), q_level(ap * 100, as_, True)]
            row.update({f"ksize__{c}": v for c, v in zip(COLS, f)})
            b, s = buy_taker[:n], ~buy_taker[:n]
            for tag, weighted in (("elvl", False), ("esize", True)):
                f = np.r_[q_trades(px[:n][b], sz[:n][b], weighted), q_trades(px[:n][s], sz[:n][s], weighted)]
                row.update({f"{tag}__{c}": v for c, v in zip(COLS, f)})
            rows.append(row)
        if not checked:  # same book features as the converter used for the earlier Kalshi runs
            ref = convert_market(meta, BOOKS, TRADES, "level", BLOCK, 10, 100.0).set_index("time")
            for row in rows:
                ref_row = ref.loc[60 * row["minute"] - 1]
                assert np.allclose([row[f"k10__{c}"] for c in COLS], ref_row[COLS].to_numpy(float)), t
            checked = True
    df = pd.DataFrame(rows)
    info = dict(markets=int(df.ticker.nunique()), rows=len(df), dropped=dropped,
                coinbase_last_minute_agrees_with_result=float(np.mean(proxy)), proxy_markets=len(proxy))
    return df, info


# ---------------------------------------------------------------- lab models
def lab_predictions(df):
    """Probabilities from the two lab models, with 10 levels and with the full book."""
    out = {}
    for name, path in (("lab_paper", "model_cache/ikica_full_models.pkl"),
                       ("lab_live", "model_cache/ikica_live_models.pkl")):
        with open(path, "rb") as f:
            models = pickle.load(f)
        for tag, suffix in (("k10", ""), ("kall", "_kall")):
            X = df[[f"{tag}__{c}" for c in COLS]].set_axis(COLS, axis=1).copy()
            X["realized_price"] = df.last_trade.fillna(df.mid * 100).fillna(50)
            ok = df.mid.notna()
            p = pd.Series(np.nan, index=df.index)
            p[ok] = ka.predict(X[ok], COLS, models)["cep_gbt"].to_numpy()
            out[name + suffix] = p.clip(0, 1)
    return out


# ---------------------------------------------------------------- Kalshi-trained
def blocks(df, book, tape):
    """Waiting block and executed block, in dollars, plus the 'quantile - mid' version."""
    X = np.c_[df[[f"{book}__{c}" for c in COLS]], df[[f"{tape}__{c}" for c in COLS]]] / 100
    shape = X - df.mid.to_numpy()[:, None]
    for start in (0, 11, 22, 33):  # an empty block (no trades on that side) carries no shape
        empty = (X[:, start:start + 11] == 0).all(axis=1)
        shape[empty, start:start + 11] = 0
    return X, shape


def fit_logit(X, y, offset, lam, lam0):
    """L2 logistic with a fixed offset; lam0 penalises the intercept. Returns (w0, w)."""
    def f(v):
        """Penalised logistic loss and its gradient."""
        z = offset + v[0] + X @ v[1:]
        loss = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * (lam * v[1:] @ v[1:] + lam0 * v[0] ** 2)
        g = 1 / (1 + np.exp(-z)) - y
        return loss, np.r_[g.sum() + lam0 * v[0], X.T @ g + lam * v[1:]]
    v = minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x
    return v[0], v[1:]


def logit_predict(Xtr, ytr, otr, Xte, ote, lam, lam0=0.0):
    """Fit a penalised logistic model on standardised features and predict the test rows."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-9] = 1
    w0, w = fit_logit((Xtr - mu) / sd, ytr, otr, lam, lam0)
    return 1 / (1 + np.exp(-(ote + w0 + (Xte - mu) / sd @ w)))


def tuned_logit(X, y, off, groups, tr, te, rng, chosen, shrink_intercept=False):
    """lambda picked by 5-fold CV over the TRAINING markets only."""
    g = groups[tr]
    mk = rng.permutation(np.unique(g))
    fold = pd.Series(np.arange(len(mk)) % 5, index=mk)[g].to_numpy()
    loss = []
    for lam in LAMBDAS:
        tot = 0.0
        for k in range(5):
            a, b = tr[fold != k], tr[fold == k]
            p = np.clip(logit_predict(X[a], y[a], off[a], X[b], off[b], lam, lam * shrink_intercept), 1e-6, 1 - 1e-6)
            tot -= np.sum(y[b] * np.log(p) + (1 - y[b]) * np.log(1 - p))
        loss.append(tot)
    lam = LAMBDAS[int(np.argmin(loss))]
    chosen.append(lam)
    return logit_predict(X[tr], y[tr], off[tr], X[te], off[te], lam, lam * shrink_intercept)


def gbt(Xtr, ytr, Xte, btr=None, bte=None):
    """Fit a small CatBoost classifier and return test probabilities."""
    m = CatBoostClassifier(iterations=200, depth=2, learning_rate=0.03, l2_leaf_reg=10,
                           loss_function="Logloss", random_seed=SEED, verbose=False, thread_count=-1,
                           allow_writing_files=False, boost_from_average=btr is None)
    m.fit(Pool(Xtr, ytr, baseline=btr))
    z = m.predict(Pool(Xte, baseline=bte), prediction_type="RawFormulaVal")
    return 1 / (1 + np.exp(-z))


def kalshi_trained(df):
    """Out-of-fold predictions: markets are never split between train and test."""
    ok = np.flatnonzero(df.mid.notna().to_numpy())
    d = df.iloc[ok]
    y = d.y.to_numpy(float)
    groups = d.ticker.to_numpy()
    off = logit(d.mid.to_numpy(), eps=0.001)
    zero = np.zeros(len(d))
    minute = d.minute.to_numpy(float)[:, None]
    dummies = np.eye(len(MINUTES))[d.minute.to_numpy() - 1]
    sets = {"": blocks(d, "k10", "elvl"), "_size": blocks(d, "ksize", "esize")}
    names = ["k_mid_recal"] + [m + s for s in sets for m in ("k_logit_book", "k_logit_mid", "k_gbt_book", "k_gbt_mid")]
    acc = {n: np.zeros(len(d)) for n in names}
    chosen = {n: [] for n in names if n.startswith("k_logit")}
    markets = np.unique(groups)
    for rep in range(N_REPEATS):
        rng = np.random.default_rng(SEED + rep)
        fold = pd.Series(rng.permutation(len(markets)) % N_FOLDS, index=markets)[groups].to_numpy()
        for k in range(N_FOLDS):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            assert not set(groups[tr]) & set(groups[te])
            acc["k_mid_recal"][te] += logit_predict(off[tr, None], y[tr], zero[tr], off[te, None], zero[te], 1e-6)
            for s, (X, shape) in sets.items():
                Xb = np.c_[X, dummies]
                Xm = np.c_[shape, dummies]
                acc["k_logit_book" + s][te] += tuned_logit(Xb, y, zero, groups, tr, te, rng, chosen["k_logit_book" + s])
                acc["k_logit_mid" + s][te] += tuned_logit(Xm, y, off, groups, tr, te, rng, chosen["k_logit_mid" + s], True)
                G = np.c_[X, minute]
                acc["k_gbt_book" + s][te] += gbt(G[tr], y[tr], G[te])
                H = np.c_[shape, d.mid.to_numpy(), minute]
                acc["k_gbt_mid" + s][te] += gbt(H[tr], y[tr], H[te], off[tr], off[te])
        print(f"repeat {rep + 1}/{N_REPEATS} done", flush=True)
    out = {}
    for n in names:
        p = pd.Series(np.nan, index=df.index)
        p.iloc[ok] = acc[n] / N_REPEATS
        out[n] = p
    lam = {n: {str(v): int(c) for v, c in zip(*np.unique(x, return_counts=True))} for n, x in chosen.items()}
    return out, lam


# ---------------------------------------------------------------- scoring
def losses(p, y):
    """Per-row Brier and log losses."""
    q = np.clip(p, 1e-3, 1 - 1e-3)
    return (p - y) ** 2, -(y * np.log(q) + (1 - y) * np.log(1 - q))


def score(df, preds):
    """Per-minute and pooled scores against the mid, bootstrapping whole markets."""
    markets = np.unique(df.ticker)
    M = len(markets)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, M, (B, M))          # the same resampled markets everywhere
    weights = np.stack([np.bincount(d, minlength=M) for d in draws]).astype(float)

    def wide(col):
        """Pivot a column to one row per market and one column per minute."""
        return df.pivot(index="ticker", columns="minute", values=col).reindex(index=markets, columns=MINUTES).to_numpy()

    Y, MID = wide("y"), wide("mid")
    per_min, pooled = [], []
    for name in preds:
        P = wide(name)
        have = np.isfinite(P) & np.isfinite(MID)
        Lp = losses(P, Y)
        Lm = losses(MID, Y)
        for j, k in enumerate(MINUTES):
            s = have[:, j]
            p, y, mid = P[s, j], Y[s, j], MID[s, j]
            idx = np.flatnonzero(s)
            row = dict(model=name, minute=k, n=int(s.sum()))
            base, base_m = scores(p, y), scores(mid, y)
            boot = {key: [] for key in ("brier", "logloss", "slope", "d_brier", "d_logloss")}
            full = np.full(M, -1)
            full[idx] = np.arange(len(idx))
            for d in draws:
                i = full[d]
                i = i[i >= 0]
                a, m = scores(p[i], y[i]), losses(mid[i], y[i])
                boot["brier"].append(a["brier"]); boot["logloss"].append(a["logloss"]); boot["slope"].append(a["slope"])
                boot["d_brier"].append(a["brier"] - m[0].mean()); boot["d_logloss"].append(a["logloss"] - m[1].mean())
            for key in ("brier", "logloss", "slope"):
                row[key] = base[key]
                row[key + "_lo"], row[key + "_hi"] = ci(boot[key])
            for key in ("brier", "logloss"):
                row["d_" + key] = base[key] - base_m[key]
                row[f"d_{key}_lo"], row[f"d_{key}_hi"] = ci(boot["d_" + key])
            per_min.append(row)
        # pooled over minutes: one average per market, so a market counts once
        cnt = have.sum(1)
        use = cnt > 0
        row = dict(model=name, markets=int(use.sum()))
        for key, i in (("brier", 0), ("logloss", 1)):
            for lab, v in ((key, Lp[i]), ("d_" + key, Lp[i] - Lm[i])):
                a = np.where(use, np.where(have, v, 0).sum(1) / np.maximum(cnt, 1), 0)
                bt = weights @ a / (weights @ use)
                row[lab] = a[use].mean()
                row[lab + "_lo"], row[lab + "_hi"] = ci(bt)
        # same comparison against the recalibrated mid: what the book adds once fitting itself is paid for
        if name.startswith("k_"):
            v = Lp[0] - losses(wide("k_mid_recal"), Y)[0]
            a = np.where(use, np.where(have, v, 0).sum(1) / np.maximum(cnt, 1), 0)
            row["d_recal_brier"] = a[use].mean()
            row["d_recal_brier_lo"], row["d_recal_brier_hi"] = ci(weights @ a / (weights @ use))
        pooled.append(row)
    return pd.DataFrame(per_min), pd.DataFrame(pooled), weights, markets


def vs_spread(df, preds, weights, markets):
    """Size of the model-minus-mid gap next to the spread, and the profit per contract (cents,
    before fees) from buying Yes at the ask when p > ask, or selling at the bid when p < bid."""
    rows = []
    d = df[df.mid.notna()]
    for name in preds:
        if name == "mid":
            continue
        s = d[d[name].notna()]
        gap = (s[name] - s.mid).abs() * 100
        buy, sell = s[name] > s.ask + 1e-9, s[name] < s.bid - 1e-9
        pnl = np.where(buy, s.y - s.ask, np.where(sell, s.bid - s.y, 0.0)) * 100
        t = pd.DataFrame({"ticker": s.ticker, "pnl": pnl, "n": (buy | sell).astype(int)})
        g = t.groupby("ticker")[["pnl", "n"]].sum().reindex(markets).fillna(0)
        with np.errstate(invalid="ignore"):
            bt = (weights @ g.pnl.to_numpy()) / (weights @ g.n.to_numpy())
        rows.append(dict(model=name, rows=len(s), median_spread_c=float(s.spread.median() * 100),
                         median_abs_gap_c=float(gap.median()), p90_abs_gap_c=float(gap.quantile(.9)),
                         share_outside_spread=float((buy | sell).mean()), trades=int((buy | sell).sum()),
                         pnl_per_trade_c=float(pnl.sum() / max((buy | sell).sum(), 1)),
                         pnl_lo=ci(bt)[0], pnl_hi=ci(bt)[1]))
    return pd.DataFrame(rows)


def figure(per_min, pooled, n_markets):
    """Plot Brier scores and their differences from the mid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [("option", "option value N(d)", "#2a78d6"), ("lab_paper", "lab model (paper)", "#e34948"),
            ("lab_live", "lab model (waiting only)", "#eda100"), ("k_logit_mid", "Kalshi: mid + book shape", "#008300"),
            ("k_gbt_book", "Kalshi: book only (trees)", "#4a3aa7")]
    fig = plt.figure(figsize=(13, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    a = fig.add_subplot(gs[0, 0])
    m = per_min[per_min.model == "mid"]
    a.errorbar(m.minute, m.brier, yerr=[m.brier - m.brier_lo, m.brier_hi - m.brier], color="k",
               marker="o", ms=3, capsize=2, label="mid")
    for key, lab, col in show:
        t = per_min[per_min.model == key]
        a.plot(t.minute, t.brier, color=col, lw=1.4, label=lab)
    a.set_title("Brier score by minute (lower = better)")
    a.legend(fontsize=8)
    b = fig.add_subplot(gs[0, 1])
    for j, (key, lab, col) in enumerate(show):
        t = per_min[per_min.model == key]
        x = t.minute + (j - 2) * 0.13
        b.errorbar(x, t.d_brier, yerr=[t.d_brier - t.d_brier_lo, t.d_brier_hi - t.d_brier], color=col,
                   fmt="o", ms=3, lw=1, label=lab)
    b.axhline(0, color="k", lw=1)
    b.set_title("Brier minus mid, same markets (below 0 = beats mid)")
    c = fig.add_subplot(gs[1, 0])
    order = ["option", "lab_paper", "lab_live", "k_mid_recal", "k_logit_mid", "k_logit_mid_size",
             "k_gbt_mid", "k_gbt_mid_size", "k_logit_book", "k_logit_book_size", "k_gbt_book", "k_gbt_book_size"]
    labels = ["option value", "lab (paper)", "lab (waiting only)", "mid recalibrated", "mid + shape, logistic",
              "mid + shape, logistic, sizes", "mid + shape, trees", "mid + shape, trees, sizes",
              "book only, logistic", "book only, logistic, sizes", "book only, trees", "book only, trees, sizes"]
    t = pooled.set_index("model").loc[order]
    ypos = np.arange(len(order))[::-1]
    c.errorbar(t.d_brier, ypos, xerr=[t.d_brier - t.d_brier_lo, t.d_brier_hi - t.d_brier], fmt="o", color="k", capsize=2)
    c.axvline(0, color="k", lw=1)
    c.set_yticks(ypos, labels, fontsize=8)
    c.set_title("All minutes together: Brier minus mid (left of 0 = beats mid)")
    d = fig.add_subplot(gs[1, 1])
    for key, lab, col in [("mid", "mid", "k")] + show:
        t = per_min[per_min.model == key]
        d.plot(t.minute, t.slope, color=col, lw=1.4, marker="o", ms=3)
        if key == "mid":
            d.fill_between(t.minute, t.slope_lo, t.slope_hi, color="k", alpha=.12)
    d.axhline(1, color="k", ls="--", lw=1)
    d.set_ylim(0, 2.5)
    d.set_title("Calibration slope (1 = calibrated; grey = 95% interval of the mid)")
    for ax in (a, b, d):
        ax.set_xlabel("minute since open")
    for ax in (a, b, c, d):
        ax.grid(alpha=.3)
    fig.suptitle(f"KXBTC15M, {n_markets} markets recorded 7-9 Dec 2026. Bars are 95% intervals (bootstrap by market). "
                 "First look: small sample.", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_models_vs_mid.png", dpi=130)
    plt.close(fig)


def main(stage):
    """Run the stage given: panel, fit, score or all."""
    OUT.mkdir(parents=True, exist_ok=True)
    panel = OUT / "panel_features.parquet"
    predf = OUT / "panel_minutes.csv"
    if stage in ("panel", "all"):
        df, info = build_panel()
        df.to_parquet(panel)
        (OUT / "panel_info.json").write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2), flush=True)
    if stage in ("fit", "all"):
        df = pd.read_parquet(panel)
        preds = lab_predictions(df)
        trained, lam = kalshi_trained(df)
        preds.update(trained)
        keep = ["ticker", "minute", "open_ms", "y", "mid", "bid", "ask", "spread", "S", "K", "sigma_1m",
                "tau_eff", "option", "n_trades"]
        pd.concat([df[keep], pd.DataFrame(preds)], axis=1).to_csv(predf, index=False)
        (OUT / "chosen_penalties.json").write_text(json.dumps(lam, indent=2))
    if stage in ("score", "all"):
        df = pd.read_csv(predf)
        info = json.loads((OUT / "panel_info.json").read_text())
        preds = ["mid", "option"] + [c for c in df.columns if c.startswith(("lab_", "k_"))]
        per_min, pooled, weights, markets = score(df, preds)
        spread = vs_spread(df, preds, weights, markets)
        per_min.to_csv(OUT / "scores_by_minute.csv", index=False)
        pooled.to_csv(OUT / "scores_all_minutes.csv", index=False)
        spread.to_csv(OUT / "gap_vs_spread.csv", index=False)
        figure(per_min, pooled, info["markets"])
        pd.set_option("display.width", 200)
        print(pooled.round(4).to_string(index=False))
        print(spread.round(3).to_string(index=False))
        for name in ("mid", "option", "lab_paper", "lab_live", "k_logit_mid", "k_gbt_book"):
            print(name)
            print(per_min[per_min.model == name][["minute", "n", "brier", "logloss", "slope", "slope_lo", "slope_hi",
                                                  "d_brier", "d_brier_lo", "d_brier_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
