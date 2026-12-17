"""B3: build data/sectors.csv (ticker -> GICS sector) for the sector slices in §8.

Source: the public S&P 500 constituents list maintained at
https://github.com/datasets/s-and-p-500-companies (scraped from Wikipedia).
Tickers in our price data that have since left the index are not on that list;
their sectors are filled in by hand below (source = "manual").

Caveat for the paper: these are *current* GICS sectors applied to the whole
sample (e.g. Communication Services only exists since 2018).

    python scripts/fetch_sectors.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
OUT = ROOT / "data" / "sectors.csv"

MANUAL = {
    "AAL": "Industrials", "AES": "Utilities", "ARM": "Information Technology",
    "AVB": "Real Estate", "BBWI": "Consumer Discretionary", "BIO": "Health Care",
    "BK": "Financials", "BLDR": "Industrials", "BWA": "Consumer Discretionary",
    "CAG": "Consumer Staples", "CE": "Materials", "CPB": "Consumer Staples",
    "CTRA": "Energy", "CTVA": "Materials", "CZR": "Consumer Discretionary",
    "DAY": "Industrials", "EMN": "Materials", "ENPH": "Information Technology",
    "EPAM": "Information Technology", "EQR": "Real Estate", "ETSY": "Consumer Discretionary",
    "FMC": "Materials", "HOLX": "Health Care", "KVUE": "Consumer Staples",
    "MHK": "Consumer Discretionary", "MKTX": "Financials", "MOH": "Health Care",
    "MSTR": "Information Technology", "MTCH": "Communication Services",
    "NET": "Information Technology", "PAYC": "Industrials", "POOL": "Consumer Discretionary",
    "RHI": "Industrials", "SEE": "Materials", "SPOT": "Communication Services",
    "TAP": "Consumer Staples", "TECH": "Health Care", "TTD": "Communication Services",
    "VFC": "Consumer Discretionary", "WHR": "Consumer Discretionary", "WSO": "Industrials",
    "ZS": "Information Technology",
}


def main():
    src = pd.read_csv(URL)
    sec = pd.DataFrame({"ticker": src["Symbol"].str.upper().str.strip(),
                        "sector": src["GICS Sector"], "source": "constituents"})
    man = pd.DataFrame({"ticker": list(MANUAL), "sector": list(MANUAL.values()), "source": "manual"})
    sec = pd.concat([sec, man[~man.ticker.isin(sec.ticker)]], ignore_index=True)

    daily = C.DATA_DIR / "daily_long.pkl"
    if daily.exists():                       # keep only tickers we have prices for
        tickers = set(pd.read_pickle(daily)["ticker"].unique())
        missing = sorted(tickers - set(sec.ticker))
        if missing:
            print(f"[sectors] WARNING no sector for {len(missing)} tickers: {missing}")
        sec = sec[sec.ticker.isin(tickers)]
    sec = sec.sort_values("ticker").reset_index(drop=True)
    OUT.parent.mkdir(exist_ok=True)
    sec.to_csv(OUT, index=False)
    print(f"[sectors] {len(sec)} tickers -> {OUT}\n{sec.sector.value_counts().to_string()}")


if __name__ == "__main__":
    main()
