"""Minute-by-minute scoring of KXBTC15M prices against the outcome (the supervisor's requests).

  1. Calibration by minute: Brier = reliability - resolution + uncertainty (Murphy), and the
     calibration slope (logit of outcome on logit of price), bootstrap CIs by market.
  2. Option-value baseline: P(up) = N(d), d = ln(S/K) / (sigma sqrt(tau_eff)), from Coinbase BTC-USD
     1-min candles. Scored against the outcome next to the Kalshi mid.

Usage:
  python kalshi_minute_eval.py fetch     # strikes from Kalshi, Coinbase candles (cached in kalshi/calib/)
  python kalshi_minute_eval.py analyze   # tables + figures in kalshi/results/minute_eval/
Uses the settled markets cached by kalshi_calibration.py (kalshi/calib/markets.json, raw/).
"""
import json, os, sys, time, datetime as dt
import urllib.request, urllib.error
import numpy as np, pandas as pd
from scipy.stats import norm

CAL = "kalshi/calib"
OUT = "kalshi/results/minute_eval" + os.environ.get("OUT_SUFFIX", "")
STRIKES = os.path.join(CAL, "strikes.json")
SPOT = os.path.join(CAL, "coinbase_btcusd_1m.csv")
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
HEADERS = {"User-Agent": "research-client"}
MINUTES = list(range(15))      # minute k = open + k minutes
VOL_WINDOW = int(os.environ.get("VOL_WINDOW", 60))  # trailing 1-min log returns used for sigma (ending at the scoring time)
MAX_SPREAD = 0.10              # Kalshi mid used only if yes_ask - yes_bid <= this (drops empty / one-sided books)
B = 1000                       # bootstrap draws (resampling markets)
SEED = 0


def get(url, tries=6):
    """GET a JSON reply, retrying on network errors."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=30) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def ts(s):
    """Unix seconds of an ISO-8601 time."""
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def markets():
    """Settled markets that have a result and a saved candle file."""
    mk = json.load(open(os.path.join(CAL, "markets.json")))
    return [m for m in mk if m["result"] in ("yes", "no")
            and os.path.exists(os.path.join(CAL, "raw", m["ticker"] + ".json"))]


# ---------------------------------------------------------------- fetch
def fetch_strikes(mk):
    """Download the strike and settlement value of each market."""
    want = {m["ticker"] for m in mk}
    lo = min(ts(m["close_time"]) for m in mk) - 60
    hi = max(ts(m["close_time"]) for m in mk) + 60
    got, cursor = {}, ""
    while True:
        d = get(f"{KALSHI}/markets?series_ticker=KXBTC15M&status=settled&limit=1000"
                f"&min_close_ts={lo}&max_close_ts={hi}" + (f"&cursor={cursor}" if cursor else ""))
        for m in d["markets"]:
            if m["ticker"] in want:
                got[m["ticker"]] = {k: m.get(k) for k in
                                    ("floor_strike", "expiration_value", "strike_type", "result")}
        cursor = d.get("cursor") or ""
        if not cursor or not d["markets"]:
            break
        time.sleep(0.2)
    for t in sorted(want - set(got)):  # fallback: one call per missing ticker
        m = get(f"{KALSHI}/markets/{t}")["market"]
        got[t] = {k: m.get(k) for k in ("floor_strike", "expiration_value", "strike_type", "result")}
        time.sleep(0.1)
    json.dump(got, open(STRIKES, "w"))
    print(f"strikes: {len(got)} of {len(want)} markets")


def fetch_spot(mk):
    """Download Coinbase BTC-USD one-minute candles covering all markets."""
    lo = min(ts(m["open_time"]) for m in mk) - 6 * 3600   # buffer for the trailing vol window
    hi = max(ts(m["close_time"]) for m in mk) + 60
    rows, start = [], lo
    while start < hi:
        end = min(start + 300 * 60, hi)
        iso = lambda x: dt.datetime.fromtimestamp(x, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        d = get(f"{COINBASE}?granularity=60&start={iso(start)}&end={iso(end)}")
        rows += d
        start = end
        time.sleep(0.25)  # public limit is ~10 req/s
    df = (pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
          .drop_duplicates("time").sort_values("time"))
    df.to_csv(SPOT, index=False)
    exp = (hi - lo) // 60
    print(f"coinbase: {len(df)} candles of ~{exp} minutes")


def fetch():
    """Download the strikes and the spot prices."""
    mk = markets()
    fetch_strikes(mk)
    fetch_spot(mk)


# ---------------------------------------------------------------- panel
def num(c, side):
    """Closing value of one side of a candle, or None if absent."""
    try:
        v = c[side]["close_dollars"]
        return None if v is None else float(v)
    except (KeyError, TypeError):
        return None


def build_panel():
    """Per market and minute: outcome, mid, spot, strike, volatility and option value.

    Returns (panel, one row per market for the proxy check, number of missing spot minutes).
    Volatility uses only past returns.
    """
    mk = markets()
    sk = json.load(open(STRIKES))
    sp = pd.read_csv(SPOT).set_index("time")
    grid = np.arange(sp.index.min(), sp.index.max() + 60, 60)
    sp = sp.reindex(grid)
    n_gap = int(sp.close.isna().sum())
    sp["close"] = sp.close.ffill()
    # candle "time" is the START of the minute; close at end = time + 60
    close_at = pd.Series(sp.close.values, index=grid + 60)              # price at time t
    ret = np.log(close_at).diff()
    sig = ret.rolling(VOL_WINDOW, min_periods=VOL_WINDOW // 2).std()    # per-minute sigma, trailing only
    avg_last = pd.Series(((sp.open + sp.high + sp.low + sp.close) / 4).values, index=grid + 60)

    rows, mrows = [], []
    for m in mk:
        t = m["ticker"]
        s = sk.get(t)
        if s is None or s.get("floor_strike") is None:
            continue
        K = float(s["floor_strike"])
        o, c = ts(m["open_time"]), ts(m["close_time"])
        y = int(m["result"] == "yes")
        ev = s.get("expiration_value")
        mrows.append(dict(ticker=t, open=o, y=y, K=K,
                          expiration_value=float(ev) if ev not in (None, "") else np.nan,
                          cb_close_avg=avg_last.get(c, np.nan), cb_close=close_at.get(c, np.nan),
                          cb_open_avg=avg_last.get(o, np.nan)))
        cs = sorted(json.load(open(os.path.join(CAL, "raw", t + ".json"))), key=lambda x: x["end_period_ts"])
        for k in MINUTES:
            tk = o + 60 * k
            upto = [x for x in cs if x["end_period_ts"] <= tk]
            mid = spread = None
            if upto:
                b, a = num(upto[-1], "yes_bid"), num(upto[-1], "yes_ask")
                if b is not None and a is not None and a >= b:
                    spread = a - b
                    if spread <= MAX_SPREAD:
                        mid = (a + b) / 2
            S, sg = close_at.get(tk, np.nan), sig.get(tk, np.nan)
            # settlement is the 60-s average before close: Brownian variance to that average is
            # sigma^2 * (tau - 1 + 1/3) minutes, tau = minutes left
            tau_eff = (15 - k) - 2 / 3
            opt = norm.cdf(np.log(S / K) / (sg * np.sqrt(tau_eff))) if np.isfinite(S * sg) else np.nan
            rows.append(dict(ticker=t, minute=k, y=y, mid=mid, spread=spread, S=S, K=K,
                             sigma_1m=sg, tau_eff=tau_eff, option=opt))
    return pd.DataFrame(rows), pd.DataFrame(mrows), n_gap


# ---------------------------------------------------------------- scores
def logit(p, eps=0.01):
    """Log-odds of p, clipped to [eps, 1 - eps]."""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def logit_slope(x, y, iters=50):
    """Fit P(y=1) = sigmoid(a + b x) by Newton. Returns (a, b); nan if separated / no convergence."""
    X = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p)
        H = (X * (p * (1 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        w += step
        if np.max(np.abs(step)) < 1e-8:
            return w[0], w[1]
    return np.nan, np.nan


def murphy(p, y, nbins=10):
    """Brier = REL - RES + UNC on 10 equal-width bins (exact up to the within-bin term, reported)."""
    bins = np.minimum((p * nbins).astype(int), nbins - 1)
    yb = y.mean()
    n = len(y)
    rel = res = 0.0
    for b in np.unique(bins):
        s = bins == b
        pk, ok, nk = p[s].mean(), y[s].mean(), s.sum()
        rel += nk * (pk - ok) ** 2
        res += nk * (ok - yb) ** 2
    bs = np.mean((p - y) ** 2)
    rel, res, unc = rel / n, res / n, yb * (1 - yb)
    return dict(brier=bs, reliability=rel, resolution=res, uncertainty=unc,
                within_bin=bs - (rel - res + unc))


def scores(p, y):
    """Brier score, log loss and calibration slope and intercept."""
    q = np.clip(p, 1e-3, 1 - 1e-3)
    a, b = logit_slope(logit(p), y.astype(float))
    return dict(brier=np.mean((p - y) ** 2),
                logloss=-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)),
                slope=b, intercept=a)


def ci(x):
    """2.5th and 97.5th percentiles of the finite values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)


# ---------------------------------------------------------------- analyses
def analysis_calibration(df, rng):
    """Murphy decomposition and calibration slope of the mid by minute, with bootstrap intervals."""
    out = []
    for k in MINUTES:
        d = df[(df.minute == k) & df.mid.notna()]
        if len(d) < 50:
            continue
        p, y = d.mid.values, d.y.values
        base = {**murphy(p, y), **scores(p, y)}
        boot = {key: [] for key in ("brier", "reliability", "resolution", "uncertainty", "slope", "intercept")}
        for _ in range(B):  # one row per market per minute, so resampling rows = resampling markets
            i = rng.integers(0, len(p), len(p))
            mm, ss = murphy(p[i], y[i]), scores(p[i], y[i])
            for key in boot:
                boot[key].append(mm[key] if key in mm else ss[key])
        row = dict(minute=k, n=len(d), share_dropped=1 - len(d) / (df.minute == k).sum())
        for key in boot:
            lo, hi = ci(boot[key])
            row.update({key: base[key], f"{key}_lo": lo, f"{key}_hi": hi})
        row["within_bin"] = base["within_bin"]
        # binned reliability is biased up by noise: its value for a perfectly calibrated forecaster
        # (outcomes drawn as Bernoulli(p)) gives the floor to compare against
        floor = [murphy(p, (rng.random(len(p)) < p).astype(float))["reliability"] for _ in range(B)]
        row["reliability_if_calibrated_median"] = np.median(floor)
        row["reliability_if_calibrated_p95"] = np.percentile(floor, 95)
        row["share_floor_above_observed"] = np.mean(np.array(floor) >= base["reliability"])
        row["p_slope_in_1.02_1.08"] = np.mean((np.array(boot["slope"]) >= 1.02) & (np.array(boot["slope"]) <= 1.08))
        out.append(row)
    return pd.DataFrame(out)


def analysis_option(df, rng):
    """Compare the option value with the mid by minute, with paired bootstrap intervals."""
    out = []
    for k in MINUTES:
        d = df[(df.minute == k) & df.option.notna()]
        both = d[d.mid.notna()]
        row = dict(minute=k, n_option=len(d), n_paired=len(both))
        # option alone (all markets that have spot data, including minute 0)
        so = scores(d.option.values, d.y.values)
        row.update({f"opt_all_{key}": v for key, v in so.items() if key in ("brier", "logloss", "slope")})
        if len(both) >= 50:
            pm, po, y = both.mid.values, both.option.values, both.y.values
            sm, sp_ = scores(pm, y), scores(po, y)
            bm = {key: [] for key in ("brier", "logloss", "slope")}
            bo = {key: [] for key in bm}
            bd = {key: [] for key in bm}
            for _ in range(B):
                i = rng.integers(0, len(y), len(y))
                a, b = scores(pm[i], y[i]), scores(po[i], y[i])
                for key in bm:
                    bm[key].append(a[key]); bo[key].append(b[key]); bd[key].append(b[key] - a[key])
            for key in bm:
                row.update({f"mid_{key}": sm[key], f"mid_{key}_lo": ci(bm[key])[0], f"mid_{key}_hi": ci(bm[key])[1],
                            f"opt_{key}": sp_[key], f"opt_{key}_lo": ci(bo[key])[0], f"opt_{key}_hi": ci(bo[key])[1],
                            f"diff_{key}": sp_[key] - sm[key],
                            f"diff_{key}_lo": ci(bd[key])[0], f"diff_{key}_hi": ci(bd[key])[1]})
            row["corr_mid_opt"] = np.corrcoef(pm, po)[0, 1]
        out.append(row)
    return pd.DataFrame(out)


def proxy_check(mr):
    """How well Coinbase reproduces the settlement result and value."""
    m = mr.dropna(subset=["cb_close_avg"])
    agree_avg = np.mean((m.cb_close_avg >= m.K).astype(int) == m.y)
    agree_close = np.mean((m.cb_close >= m.K).astype(int) == m.y)
    e = m.dropna(subset=["expiration_value"])
    diff_exp = e.cb_close_avg - e.expiration_value
    diff_strike = (m.cb_open_avg - m.K)
    near = (m.K - m.cb_close_avg).abs()
    dis = m[(m.cb_close_avg >= m.K).astype(int) != m.y]
    return dict(n_markets=len(m),
                agree_last_minute_avg=agree_avg, agree_last_close=agree_close,
                n_disagree=int(len(dis)),
                disagree_median_abs_gap_usd=float(near.loc[dis.index].median()) if len(dis) else None,
                expiration_value_minus_coinbase_mean_usd=float(-diff_exp.mean()),
                expiration_value_minus_coinbase_median_abs_usd=float(diff_exp.abs().median()),
                strike_minus_coinbase_open_median_abs_usd=float(diff_strike.abs().median()),
                result_matches_expiration_value=float(np.mean((e.expiration_value >= e.K).astype(int) == e.y)))


def figures(cal, opt):
    """Plot calibration by minute and option value against the mid."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Figure 1: Murphy decomposition and calibration slope of the Kalshi mid
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    for key, lab in (("brier", "Brier"), ("uncertainty", "uncertainty (base rate)"),
                     ("resolution", "resolution (higher = better)"), ("reliability", "reliability (miscalibration, lower = better)")):
        a.plot(cal.minute, cal[key], marker="o", ms=3, label=lab)
        a.fill_between(cal.minute, cal[f"{key}_lo"], cal[f"{key}_hi"], alpha=.2)
    a.plot(cal.minute, cal.reliability_if_calibrated_p95, "k:", lw=1, label="reliability, 95th pct if perfectly calibrated")
    a.set_xlabel("minute since open"); a.set_title("Kalshi mid: Brier = reliability - resolution + uncertainty")
    a.grid(alpha=.3); a.legend(fontsize=8)
    a = ax[1]
    a.axhspan(1.02, 1.08, color="orange", alpha=.3, label="paper CEMH factor 1.02-1.08")
    a.axhline(1, color="k", ls="--", lw=1, label="perfect calibration")
    a.errorbar(cal.minute, cal.slope, yerr=[cal.slope - cal.slope_lo, cal.slope_hi - cal.slope],
               marker="o", ms=4, capsize=2, label="Kalshi mid, 95% bootstrap CI")
    a.set_xlabel("minute since open"); a.set_ylabel("slope b in logit P(yes) = a + b logit(mid)")
    a.set_title("Calibration slope by minute"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_calibration_by_minute.png"), dpi=130); plt.close(fig)

    # Figure 2: Kalshi mid vs option value
    o = opt.dropna(subset=["mid_brier"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, key, title in zip(ax, ("brier", "logloss", "slope"), ("Brier (lower = better)", "log loss (lower = better)",
                                                                   "calibration slope (1 = calibrated)")):
        for src, lab in (("mid", "Kalshi mid"), ("opt", "option value N(d)")):
            a.errorbar(o.minute + (0.1 if src == "opt" else -0.1), o[f"{src}_{key}"],
                       yerr=[o[f"{src}_{key}"] - o[f"{src}_{key}_lo"], o[f"{src}_{key}_hi"] - o[f"{src}_{key}"]],
                       marker="o", ms=4, capsize=2, label=lab)
        if key == "slope":
            a.axhline(1, color="k", ls="--", lw=1)
            a.axhspan(1.02, 1.08, color="orange", alpha=.3)
        a.set_title(title); a.set_xlabel("minute since open"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle("KXBTC15M: Kalshi mid vs digital-option value (same markets, 95% bootstrap CI by market)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_option_vs_mid.png"), dpi=130); plt.close(fig)


def analyze():
    """Run all minute-by-minute analyses and write tables and figures."""
    os.makedirs(OUT, exist_ok=True)
    df, mr, n_gap = build_panel()
    df.to_csv(os.path.join(OUT, "panel_minutes.csv"), index=False)
    rng = np.random.default_rng(SEED)
    cal = analysis_calibration(df, rng)
    cal.to_csv(os.path.join(OUT, "calibration_by_minute.csv"), index=False)
    opt = analysis_option(df, rng)
    opt.to_csv(os.path.join(OUT, "option_vs_mid_by_minute.csv"), index=False)
    px = proxy_check(mr)
    px.update(coinbase_missing_minutes_filled=n_gap, vol_window_minutes=VOL_WINDOW, max_spread=MAX_SPREAD,
              bootstrap_draws=B, n_markets=int(df.ticker.nunique()))
    json.dump(px, open(os.path.join(OUT, "proxy_check.json"), "w"), indent=2, default=float)
    figures(cal, opt)
    pd.set_option("display.width", 200)
    print(json.dumps(px, indent=1, default=float))
    print(cal[["minute", "n", "brier", "reliability", "reliability_if_calibrated_p95", "share_floor_above_observed", "resolution",
               "uncertainty", "slope", "slope_lo", "slope_hi"]].round(4).to_string(index=False))
    print(opt[["minute", "n_option", "opt_all_brier", "opt_all_slope"]].round(4).to_string(index=False))
    cols = ["minute", "n_paired", "mid_brier", "opt_brier", "diff_brier_lo", "diff_brier_hi",
            "mid_logloss", "opt_logloss", "mid_slope", "opt_slope", "opt_slope_lo", "opt_slope_hi", "corr_mid_opt"]
    print(opt[[c for c in cols if c in opt]].round(4).to_string(index=False))


if __name__ == "__main__":
    {"fetch": fetch, "analyze": analyze}[sys.argv[1]]()
