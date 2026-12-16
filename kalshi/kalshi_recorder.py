"""Record Kalshi 15-minute order books from the free public API.

Kalshi keeps no order book history, so this takes the "photos" ourselves:
every second it asks for the current full book of the open market in a series
(default KXBTC15M, "BTC price up in next 15 mins?") and appends it to a file.
When a market closes it moves on to the next one.

No account or API key is needed. The public endpoint has rate limits that the
docs do not state, so the script polls once per second and backs off on HTTP 429.

Output, one folder per series under --out (default kalshi_books/):
  <ticker>.jsonl      one line per poll while the market is open; gzipped to
  <ticker>.jsonl.gz   when it closes (a crash leaves the plain file, which
                      kalshi_load.py also reads). One line per poll:
      {"t": local UTC time in ms, "lat_ms": request time,
       "yes": [[price, size], ...], "no": [[price, size], ...]}
      Kalshi lists buy offers only. "yes" = bids for Yes, "no" = bids for No.
      A No bid at p is a Yes ask at 1 - p (see kalshi_load.py).
  markets.jsonl       one line per market seen (open and close time, strike).
  results.jsonl       one line per finished market, fetched a few minutes after
                      close: result ("yes"/"no"), expiration_value, settlement_ts.
  spot_<YYYYMMDD>.jsonl   (with --spot, default for BTC series) the Coinbase
      BTC-USD ticker once a second, from its own thread:
      {"t": local UTC ms, "bid", "ask", "price", "ex_t": exchange time}
      Reference for the digital-option fair value (spot, strike, time left, vol).
      Coinbase is a proxy: Kalshi settles on the CF Benchmarks BRTI index.

Run:
  python3 kalshi_recorder.py                      # until stopped with Ctrl+C
  python3 kalshi_recorder.py --minutes 60         # one hour
"""
import argparse
import fcntl
import gzip
import json
import os
import shutil
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://api.elections.kalshi.com/trade-api/v2"
HEADERS = {"User-Agent": "research-client", "Accept": "application/json"}
SPOT_URL = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
RESULT_DELAY = 180  # seconds after close before asking for the settled result


def get(path, timeout=10):
    """GET a JSON reply from the Kalshi API."""
    req = urllib.request.Request(API + path, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def parse_ts(s):
    """Parse an ISO-8601 time."""
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def current_market(series):
    """The open market whose trading window contains now, or None."""
    # Select by trading window, not by status: the list filtered on status=open
    # showed the next market up to about 30 s late in testing.
    now = datetime.now(timezone.utc)
    n = int(now.timestamp())
    markets = get(f"/markets?series_ticker={series}&min_close_ts={n}"
                  f"&max_close_ts={n + 3600}&limit=20")["markets"]
    live = [m for m in markets if parse_ts(m["open_time"]) <= now < parse_ts(m["close_time"])]
    return min(live, key=lambda m: m["close_time"]) if live else None


def to_pairs(levels):
    """Convert book levels to [price, size] floats."""
    return [[float(p), float(s)] for p, s in (levels or [])]


def record_spot(out, stop, interval):
    """Poll the Coinbase BTC-USD ticker until stop is set. One file per UTC day."""
    fh, day, n, n_err = None, None, 0, 0
    while not stop.is_set():
        t0 = time.time()
        d = datetime.now(timezone.utc).strftime("%Y%m%d")
        if d != day:
            if fh:
                fh.close()
            day, fh = d, open(out / f"spot_{d}.jsonl", "a", buffering=1)
        try:
            req = urllib.request.Request(SPOT_URL, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=5) as r:
                q = json.load(r)
            fh.write(json.dumps({"t": int(time.time() * 1000), "bid": float(q["bid"]),
                                 "ask": float(q["ask"]), "price": float(q["price"]),
                                 "ex_t": q.get("time")}) + "\n")
            n += 1
            if n % 60 == 0:
                fh.flush()
        except Exception as e:  # keep the thread alive whatever happens
            n_err += 1
            if n_err % 30 == 1:
                print(f"  spot request failed ({n_err}): {e}", flush=True)
            time.sleep(2)
        stop.wait(max(0.0, interval - (time.time() - t0)))
    if fh:
        fh.close()
    print(f"spot done: {n} quotes, {n_err} errors", flush=True)


def fetch_results(out, pending):
    """Write the settled result of markets whose close is RESULT_DELAY s past."""
    now = time.time()
    for item in list(pending):
        ticker, due = item
        if now < due:
            continue
        try:
            m = get(f"/markets/{ticker}")["market"]
        except Exception as e:
            print(f"  result lookup failed for {ticker}: {e}", flush=True)
            item[1] = now + 60
            continue
        if m.get("result") not in ("yes", "no"):
            item[1] = now + 60  # not settled yet, try again in a minute
            continue
        with open(out / "results.jsonl", "a") as rf:
            rf.write(json.dumps({k: m.get(k) for k in (
                "ticker", "result", "expiration_value", "floor_strike",
                "settlement_ts", "volume_fp", "open_interest_fp")}) + "\n")
        pending.remove(item)
        print(f"  result {ticker}: {m['result']}", flush=True)


def compress(path):
    """Gzip a closed market file, keeping any .gz parts written before."""
    gz = path.with_suffix(".jsonl.gz")
    tmp = path.with_suffix(".jsonl.gz.tmp")
    try:
        with open(tmp, "wb") as dst:
            if gz.exists():  # earlier run's part: gzip members can be concatenated
                with open(gz, "rb") as src:
                    shutil.copyfileobj(src, dst)
            with open(path, "rb") as src, gzip.open(dst, "wb") as z:
                shutil.copyfileobj(src, z)
        os.replace(tmp, gz)
        path.unlink()
    except Exception as e:
        print(f"  compress failed for {path.name}, plain file kept: {e!r}", flush=True)


def record(series, out_dir, minutes, interval, spot):
    """Poll the open market's book until stopped, one file per market, and fetch results."""
    out = Path(out_dir) / series
    out.mkdir(parents=True, exist_ok=True)
    stop_at = time.time() + minutes * 60 if minutes else None
    market, fh, close_at = None, None, 0.0
    n_polls = n_errors = 0
    backoff = interval
    pending = []  # [ticker, time to ask for result]
    stop = threading.Event()
    if spot:
        spot_thread = threading.Thread(target=record_spot, args=(out, stop, interval), daemon=True)
        spot_thread.start()

    try:
        while stop_at is None or time.time() < stop_at:
            t0 = time.time()
            if pending:
                try:
                    fetch_results(out, pending)
                except Exception as e:
                    print(f"  result step failed: {e!r}", flush=True)
            if market is None or t0 >= close_at:
                if fh:
                    fh.close()
                    fh = None
                    compress(out / f"{market['ticker']}.jsonl")
                    pending.append([market["ticker"], close_at + RESULT_DELAY])
                    print(f"  closed {market['ticker']}", flush=True)
                try:
                    market = current_market(series)
                except Exception as e:  # any bad reply: retry, never crash
                    print(f"  market lookup failed: {e!r}", flush=True)
                    market = None
                if market is None:
                    # The next market can take a few seconds to show as open.
                    # Retry fast, because the start of a round matters most.
                    time.sleep(1)
                    continue
                close_at = parse_ts(market["close_time"]).timestamp()
                with open(out / "markets.jsonl", "a") as mf:
                    mf.write(json.dumps({k: market.get(k) for k in (
                        "ticker", "event_ticker", "title", "open_time", "close_time",
                        "floor_strike", "yes_sub_title")}) + "\n")
                fh = open(out / f"{market['ticker']}.jsonl", "a", buffering=1)
                print(f"recording {market['ticker']}  closes {market['close_time']}", flush=True)

            try:
                book = get(f"/markets/{market['ticker']}/orderbook")["orderbook_fp"]
                t1 = time.time()
                fh.write(json.dumps({
                    "t": int(t1 * 1000), "lat_ms": int((t1 - t0) * 1000),
                    "yes": to_pairs(book.get("yes_dollars")),
                    "no": to_pairs(book.get("no_dollars")),
                }) + "\n")
                n_polls += 1
                backoff = interval
                if n_polls % 60 == 0:
                    fh.flush()
                    print(f"  {n_polls} polls, {n_errors} errors", flush=True)
            except urllib.error.HTTPError as e:
                n_errors += 1
                if e.code == 429:
                    backoff = min(backoff * 2, 30)
                    print(f"  rate limited, waiting {backoff:.0f} s", flush=True)
                    time.sleep(backoff)
                    continue
                print(f"  HTTP {e.code}", flush=True)
            except Exception as e:  # network, bad JSON, missing keys: skip this poll
                n_errors += 1
                print(f"  request failed: {e!r}", flush=True)

            time.sleep(max(0.0, interval - (time.time() - t0)))
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        stop.set()
        if spot:
            spot_thread.join(timeout=15)  # let it close its gzip file
        if fh:
            fh.close()
        if pending:
            print(f"results still pending: {[p[0] for p in pending]}", flush=True)
        print(f"done: {n_polls} polls, {n_errors} errors", flush=True)


def main():
    """Parse options, take the single-recorder lock and start recording."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="KXBTC15M")
    ap.add_argument("--out", default="kalshi_books")
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between polls")
    ap.add_argument("--spot", action=argparse.BooleanOptionalAction, default=None,
                    help="also record the Coinbase BTC-USD ticker (default: on for BTC series)")
    a = ap.parse_args()
    # Stop cleanly on kill (SIGTERM) and Ctrl+C. Background jobs ignore SIGINT
    # unless it is set back here.
    def _stop(signum, frame):
        """Turn a stop signal into KeyboardInterrupt so files are closed cleanly."""
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    # One recorder per series: a second one writing the same files corrupts them.
    lock = open(f"/tmp/kalshi_recorder_{a.series}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another recorder is already running for this series, exiting", flush=True)
        sys.exit(3)
    spot = a.spot if a.spot is not None else "BTC" in a.series.upper()
    record(a.series, a.out, a.minutes, a.interval, spot)


if __name__ == "__main__":
    main()
