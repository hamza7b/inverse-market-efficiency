"""Download the recorded Kalshi order books and trades (7-9 December 2026, plus 28 November).

They were recorded live from Kalshi's public API with kalshi_recorder.py and kalshi_trades.py and
cannot be downloaded again from Kalshi. They are attached to the GitHub release `data-2026-12` of this
repository as one zip (359 MB, 470 MB unpacked), because they are too large for the repository itself.

    python kalshi/download_recordings.py

Puts kalshi_books/KXBTC15M/ and kalshi_trades/KXBTC15M/ in the repository root, after checking the
SHA-256 checksum. Needed only by the steps that rebuild the per-minute panel from the books
(reproduce.py: kalshi models_panel, depth, convert_*); the panel itself is committed.
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/hamza7b/inverse-market-efficiency/releases/download/data-2026-12/kalshi_recordings_2026-12.zip"
SHA256 = "9eafab6223013fb766f323a1da8de23c9684c9f08996ba6ff13e22aef26c63af"
ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "kalshi_recordings_2026-12.zip"


def sha256(path):
    """SHA-256 of a file, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    """Download the recordings archive if absent, check its hash and unpack it."""
    if not URL:
        sys.exit("The download link is not set yet (URL in kalshi/download_recordings.py).")
    if not TARGET.exists():
        print(f"downloading {URL} ...")
        urllib.request.urlretrieve(URL, TARGET)
    if SHA256 and sha256(TARGET) != SHA256:
        sys.exit(f"checksum mismatch for {TARGET.name}: delete it and download again")
    with zipfile.ZipFile(TARGET) as z:
        z.extractall(ROOT)
    print("extracted kalshi_books/ and kalshi_trades/")


if __name__ == "__main__":
    main()
