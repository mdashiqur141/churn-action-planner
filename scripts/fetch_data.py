"""Download the UCI "Iranian Churn" data set and store the CSV unchanged.

Usage:
    python scripts/fetch_data.py

Writes data/customer_churn.csv (the file "Customer Churn.csv" from the UCI zip,
byte for byte) and prints its SHA-256.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    resp = requests.get(URL, headers={"User-Agent": "data-fetch/1.0"}, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        content = zf.read("Customer Churn.csv")
    out = ROOT / "data" / "customer_churn.csv"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(content)
    print(f"{out.name}: {len(content):,d} bytes, {content.count(b'\n') - 1:,d} rows, "
          f"sha256={hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
