#!/usr/bin/env python3
"""Download one Telonex Parquet file and print what is inside.

Each download uses one of your free-trial downloads (5 in total), so check the
arguments before you run it.

    export TELONEX_API_KEY="your_key"
    python telonex_download.py --channel book_snapshot_25 --date 2026-01-20 \
        --slug will-the-us-strike-iran-next-433 --outcome Yes

Valid channels (from the API's error message): trades, quotes, book_snapshot_5,
book_snapshot_25, book_snapshot_full, onchain_fills, all_onchain_fills,
crypto_prices, derivative_ticker. The book_snapshot channels hold the order book
(top 5 levels, top 25 levels, or the full depth).
"""
import argparse
import os
import sys

import requests

BASE_URL = "https://api.telonex.io/v1/downloads/polymarket"
# Channel names as listed in the API's own error message.
CHANNELS = ["trades", "quotes", "book_snapshot_5", "book_snapshot_25", "book_snapshot_full",
            "onchain_fills", "all_onchain_fills", "crypto_prices", "derivative_ticker"]


def download(url, params, api_key, out_path):
    # requests drops the Authorization header when a redirect goes to another host,
    # which matches what curl -L does.
    """Stream one Telonex file to disk and return its size."""
    with requests.get(url, params=params, headers={"Authorization": f"Bearer {api_key}"},
                      stream=True, timeout=120, allow_redirects=True) as response:
        if response.status_code != 200:
            sys.exit(f"HTTP {response.status_code}: {response.text[:300]}")
        size = 0
        with open(out_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
                size += len(chunk)
    return size


def inspect(path):
    """Print rows, columns and time range of a Parquet file."""
    try:
        import pandas as pd
        frame = pd.read_parquet(path)
    except ImportError:
        print("Install pandas and pyarrow to inspect the file: pip install pandas pyarrow")
        return
    except Exception as error:  # unreadable file, wrong format, missing engine
        print(f"Could not read the file as Parquet: {error}")
        return
    print(f"Rows: {len(frame)}")
    print("Columns and types:")
    print(frame.dtypes.to_string())
    print("First rows:")
    print(frame.head(5).to_string())
    for column in frame.columns:
        if "time" in column.lower() or column.lower() in {"ts", "timestamp"}:
            print(f"Range of {column}: {frame[column].min()} to {frame[column].max()}")


def main():
    """Command-line entry point of the downloader."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channel", required=True, choices=CHANNELS)
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--slug", required=True, help="Market slug from the polymarket.com URL")
    parser.add_argument("--outcome", required=True, help="Yes or No")
    parser.add_argument("--out", help="Output path (default: <channel>_<date>_<outcome>.parquet)")
    parser.add_argument("--base-url", default=BASE_URL, help="Override for testing")
    args = parser.parse_args()

    api_key = os.environ.get("TELONEX_API_KEY")
    if not api_key:
        sys.exit("Set the TELONEX_API_KEY environment variable first.")

    out_path = args.out or f"{args.channel}_{args.date}_{args.outcome}.parquet"
    url = f"{args.base_url}/{args.channel}/{args.date}"
    size = download(url, {"slug": args.slug, "outcome": args.outcome}, api_key, out_path)
    print(f"Saved {out_path} ({size / 1e6:.2f} MB)")
    inspect(out_path)


if __name__ == "__main__":
    main()