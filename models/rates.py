"""The U.S. risk-free rate: the yield on 3-month Treasury bills.

    rate = market_risk_free()      # RiskFree(rate=0.0391, as_of=date(...), source="3-month Treasury bill (FRED DGS3MO)")

The live value comes from FRED series DGS3MO (daily, no API key needed). If FRED can't be
reached, the last quarter-end federal funds rate in data/macro.csv is used instead, and the
source says so. Rates are fractions (0.0391 = 3.91%).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import StringIO
from urllib.request import urlopen

import pandas as pd

from models.macro import load_macro

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
TIMEOUT_SECONDS = 20  # FRED often takes ~8s; the answer is cached for a day (app/services/model_source.py)


@dataclass(frozen=True)
class RiskFree:
    rate: float  # annual, as a fraction
    as_of: date
    source: str
    live: bool  # True when it came from today's market data, False for the saved fallback


def parse_fred_csv(text: str) -> tuple[float, date]:
    """Takes FRED's CSV for one series (percent); returns its latest value as a fraction and its date."""
    df = pd.read_csv(StringIO(text), index_col=0, parse_dates=True)
    series = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
    if series.empty:
        raise ValueError("FRED returned no values")
    return float(series.iloc[-1]) / 100, series.index[-1].date()


def fallback_risk_free() -> RiskFree:
    """The last quarter-end federal funds rate saved in data/macro.csv."""
    macro = load_macro()
    return RiskFree(float(macro["policy_rate"].iloc[-1]) / 100, macro.index[-1].date(),
                    "Federal funds rate, last quarter-end (data/macro.csv)", live=False)


def market_risk_free(timeout: float = TIMEOUT_SECONDS) -> RiskFree:
    """Returns today's 3-month Treasury bill yield from FRED, or the saved fallback if FRED
    can't be reached."""
    try:
        with urlopen(FRED_URL, timeout=timeout) as response:
            rate, as_of = parse_fred_csv(response.read().decode())
        return RiskFree(rate, as_of, "3-month Treasury bill (FRED DGS3MO)", live=True)
    except Exception:  # offline, FRED down, format changed: keep the dashboard working
        return fallback_risk_free()
