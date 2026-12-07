"""Download the U.S. macro series that link this project to the Federal Reserve project.

Run from the repo root, then commit data/macro.csv so everyone shares the same data:
    python3 data/load_macro.py

Same FRED series as the Fed project (no API key needed for these downloads). Saved as one
value per quarter, taken at the end of the quarter so it lines up with each quarter's fund
returns:
    policy_rate   FEDFUNDS  federal funds rate, % (last month of the quarter)
    yield_10y     DGS10     10-year Treasury yield, % (last trading day of the quarter)
    inflation     PCEPILFE  core PCE inflation over the past 12 months, % (last month)
    unemployment  UNRATE    unemployment rate, % (last month)
    natural_unemployment  NROU  CBO's natural rate of unemployment, % (the Fed project's u*)
FRED revises past values from time to time, so re-downloading can change results slightly:
tell the team before committing a new macro.csv.
"""
from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "macro.csv"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
START = "1990-01-01"


def fred(series_id: str) -> pd.Series:
    """Takes a FRED series ID; returns the series with a date index (missing values dropped)."""
    with urlopen(URL.format(series_id), timeout=60) as response:
        df = pd.read_csv(StringIO(response.read().decode()), index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().rename(series_id)


def main() -> None:
    quarter_end = lambda s: s.resample("QE").last()  # noqa: E731  last value in each quarter
    pce = fred("PCEPILFE")
    macro = pd.DataFrame({
        "policy_rate": quarter_end(fred("FEDFUNDS")),
        "yield_10y": quarter_end(fred("DGS10")),
        "inflation": quarter_end(100 * (pce / pce.shift(12) - 1)),
        "unemployment": quarter_end(fred("UNRATE")),
        "natural_unemployment": quarter_end(fred("NROU")),
    }).loc[START:].round(4)
    macro.index.name = "quarter_end"
    macro = macro[macro.index <= pd.Timestamp.today()]  # only quarters that have ended
    while len(macro) and macro.iloc[-1].isna().any():  # and every series has reported
        macro = macro.iloc[:-1]
    macro.to_csv(OUT)
    print(f"Saved {OUT}: {len(macro)} quarters, {macro.index.min().date()} to {macro.index.max().date()}")
    print(macro.tail(4).to_string())


if __name__ == "__main__":
    main()
