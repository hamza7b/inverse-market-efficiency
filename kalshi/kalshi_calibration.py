"""Calibration test of Kalshi KXBTC15M prices: do contracts at p cents win about p% of the time?

Usage:
  python kalshi_calibration.py download   # list settled markets (~14 days) and cache 1-min candles
  python kalshi_calibration.py analyze    # Brier scores, calibration tables, logit fit, chart
Free public API, no account, no key.
"""
import json, os, sys, time, datetime as dt
import urllib.request, urllib.error
import numpy as np, pandas as pd

API = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "research-client"}
SERIES = "KXBTC15M"
DAYS_BACK = 14
CHECKPOINTS = [1, 3, 5, 8, 10, 12, 14]
OUT = "kalshi/calib"
RAW = os.path.join(OUT, "raw")


def get(path, tries=5):
    """GET a JSON reply from the Kalshi API, retrying on rate limits and network errors."""
    for k in range(tries):
        try:
            req = urllib.request.Request(API + path, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            time.sleep(2 ** k)
        except (urllib.error.URLError, TimeoutError):
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def ts(s):
    """Unix seconds of an ISO-8601 time."""
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def list_markets():
    """Settled markets of the series closed within the last DAYS_BACK days."""
    stop = time.time() - DAYS_BACK * 86400
    rows, cursor = [], ""
    while True:
        d = get(f"/markets?series_ticker={SERIES}&status=settled&limit=1000" + (f"&cursor={cursor}" if cursor else ""))
        ms = d["markets"]
        rows += [{k: m.get(k) for k in ("ticker", "open_time", "close_time", "result")} for m in ms]
        cursor = d.get("cursor") or ""
        if not cursor or not ms or ts(ms[-1]["close_time"]) < stop:
            break
        time.sleep(0.1)
    rows = [r for r in rows if ts(r["close_time"]) >= stop]
    return rows


def download():
    """Save the market list and one-minute candles; existing files are skipped."""
    os.makedirs(RAW, exist_ok=True)
    mk = list_markets()
    with open(os.path.join(OUT, "markets.json"), "w") as f:
        json.dump(mk, f)
    print(f"{len(mk)} settled markets", flush=True)
    for i, m in enumerate(mk):
        fn = os.path.join(RAW, m["ticker"] + ".json")
        if os.path.exists(fn):
            continue
        d = get(f"/series/{SERIES}/markets/{m['ticker']}/candlesticks"
                f"?start_ts={ts(m['open_time'])}&end_ts={ts(m['close_time'])}&period_interval=1")
        with open(fn + ".tmp", "w") as f:
            json.dump(d.get("candlesticks", []), f)
        os.replace(fn + ".tmp", fn)  # atomic, so a stopped run resumes cleanly
        if i % 100 == 0:
            print(i, m["ticker"], flush=True)
        time.sleep(0.1)


def num(c, side):
    """Closing value of one side of a candle, or None if absent."""
    try:
        v = c[side]["close_dollars"]
        return None if v is None else float(v)
    except (KeyError, TypeError):
        return None


def build_panel():
    """One row per market and checkpoint minute with mid, last trade and outcome."""
    mk = json.load(open(os.path.join(OUT, "markets.json")))
    rows = []
    for m in mk:
        if m["result"] not in ("yes", "no"):
            continue
        fn = os.path.join(RAW, m["ticker"] + ".json")
        if not os.path.exists(fn):
            continue
        cs = sorted(json.load(open(fn)), key=lambda c: c["end_period_ts"])
        o = ts(m["open_time"])
        for k in CHECKPOINTS:
            upto = [c for c in cs if c["end_period_ts"] <= o + 60 * k]
            mid = last = None
            if upto:
                c = upto[-1]  # latest minute at or before the checkpoint (book state carries over)
                b, a = num(c, "yes_bid"), num(c, "yes_ask")
                if b is not None and a is not None and b > 0.005 and a < 0.995:
                    mid = (b + a) / 2
                for c2 in reversed(upto):  # last trade so far
                    p = num(c2, "price")
                    if p is not None:
                        last = p
                        break
            rows.append(dict(ticker=m["ticker"], minute=k, mid=mid, last=last,
                             y=int(m["result"] == "yes")))
    return pd.DataFrame(rows)


def logit_fit(p, y):
    """Logistic regression of the outcome on the logit of the price."""
    import statsmodels.api as sm
    p = np.clip(p, 0.01, 0.99)
    X = sm.add_constant(np.log(p / (1 - p)))
    r = sm.Logit(y, X).fit(disp=0)
    return dict(intercept=r.params[0], intercept_se=r.bse[0], slope=r.params[1], slope_se=r.bse[1])


def analyze():
    """Calibration and Brier score by checkpoint; writes tables, summary and figure."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = build_panel()
    df.to_csv(os.path.join(OUT, "panel.csv"), index=False)
    n_mk = df.ticker.nunique()
    base = df.groupby("ticker").y.first().mean()
    summ = dict(n_markets=int(n_mk), base_rate_yes=base, checkpoints={})
    tables = []
    for k in CHECKPOINTS:
        d = df[df.minute == k]
        s = {}
        for col in ("mid", "last"):
            e = d.dropna(subset=[col])
            p, y = e[col].values, e.y.values
            br = float(np.mean((p - y) ** 2))
            s[col] = dict(n=int(len(e)), brier=br, brier_coinflip=0.25,
                          brier_base_rate=float(np.mean((y.mean() - y) ** 2)),
                          **logit_fit(p, y))
            bins = np.minimum((p * 10).astype(int), 9)
            for b in range(10):
                sel = bins == b
                if sel.sum() == 0:
                    continue
                w = y[sel].mean()
                tables.append(dict(minute=k, price=col, bin=f"{b/10:.1f}-{(b+1)/10:.1f}",
                                   count=int(sel.sum()), mean_price=p[sel].mean(), win_rate=w,
                                   se=np.sqrt(w * (1 - w) / sel.sum())))
        summ["checkpoints"][k] = s
    tab = pd.DataFrame(tables)
    tab.to_csv(os.path.join(OUT, "calibration_table.csv"), index=False)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2, default=float)

    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for a, col in zip(ax, ("mid", "last")):
        a.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for k in (1, 5, 10, 14):
            t = tab[(tab.minute == k) & (tab.price == col)]
            a.errorbar(t.mean_price, t.win_rate, yerr=1.96 * t.se, marker="o", ms=4, capsize=2, label=f"min {k}")
        a.set_title(f"{'Book mid' if col == 'mid' else 'Last trade'} (KXBTC15M, {n_mk} markets)")
        a.set_xlabel("price"); a.grid(alpha=.3); a.legend()
    ax[0].set_ylabel("share that settled YES")
    fig.text(0.5, 0.005, "Bars: 95% binomial CI, too narrow because back-to-back BTC markets are correlated.", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "calibration.png"), dpi=130)

    print(f"markets {n_mk}, base rate yes {base:.3f}")
    print("min  n_mid  brier_mid  brier_last  base  slope_mid(se)  int_mid(se)")
    for k, s in summ["checkpoints"].items():
        m, l = s["mid"], s["last"]
        print(f"{k:>3} {m['n']:>6} {m['brier']:.4f}    {l['brier']:.4f}    {m['brier_base_rate']:.4f}  "
              f"{m['slope']:.2f}({m['slope_se']:.2f})  {m['intercept']:.2f}({m['intercept_se']:.2f})")


if __name__ == "__main__":
    {"download": download, "analyze": analyze}[sys.argv[1]]()
