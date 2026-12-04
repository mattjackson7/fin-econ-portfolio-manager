"""Download the daily market series used for currency exposure and shock scenarios.

Run from the repo root, then commit data/factors.csv so everyone shares the same data:
    python3 data/load_factors.py

From FRED (no API key needed), one value per trading day:
    dollar     DTWEXBGS      Nominal broad U.S. dollar index (goods and services), Jan 2006 = 100
    oil        DCOILWTICO    WTI crude oil, $ per barrel
    bitcoin    CBBTCUSD      Bitcoin, $ (Coinbase)
    hy_spread  BAMLH0A0HYM2  High-yield bond spread over Treasuries, % (FRED only keeps ~3 years)
Used by models/fx.py (dollar) and models/shocks.py (all of them). FRED revises past values from
time to time: tell the team before committing a new factors.csv.
"""
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "factors.csv"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
SERIES = {"dollar": "DTWEXBGS", "oil": "DCOILWTICO", "bitcoin": "CBBTCUSD", "hy_spread": "BAMLH0A0HYM2"}
START = "2000-01-01"


def fred(series_id: str) -> pd.Series:
    """Takes a FRED series ID; returns the series with a date index (missing values dropped)."""
    with urlopen(URL.format(series_id), timeout=60) as response:
        df = pd.read_csv(StringIO(response.read().decode()), index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().rename(series_id)


def main() -> None:
    factors = pd.DataFrame({name: fred(sid) for name, sid in SERIES.items()}).loc[START:]
    factors.index.name = "date"
    factors = factors.dropna(how="all").round(4)
    factors.to_csv(OUT)
    print(f"Saved {OUT}: {len(factors)} days, {factors.index.min().date()} to {factors.index.max().date()}")
    for name in factors:
        s = factors[name].dropna()
        print(f"  {name}: {s.index.min().date()} to {s.index.max().date()}, last {s.iloc[-1]}")


if __name__ == "__main__":
    main()
