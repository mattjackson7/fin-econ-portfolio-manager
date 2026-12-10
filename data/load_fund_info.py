"""Download public facts about each fund from Yahoo Finance into data/fund_info.csv.

Run from the repo root (data/update_all.py does this for you):
    python3 data/load_fund_info.py

For every fund in data/funds.csv: total assets (in $ millions), net expense ratio (%), inception
date and Yahoo's category. These are public, so they can be committed; the fund size sets each
fund's weight in the reference portfolio. Bloomberg data (ESG scores, ratings) are not used here:
they stay private (see data/README.md).
"""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA = Path(__file__).resolve().parent
OUT = DATA / "fund_info.csv"


def info(ticker: str) -> dict:
    """Takes a ticker; returns its public facts from Yahoo (blank where Yahoo has none)."""
    i = yf.Ticker(ticker).info or {}
    inception = i.get("fundInceptionDate")
    return {"ticker": ticker,
            "total_net_assets": None if i.get("totalAssets") is None else round(i["totalAssets"] / 1e6, 2),
            "expense_ratio": i.get("netExpenseRatio", i.get("annualReportExpenseRatio")),
            "inception_date": None if inception is None else datetime.fromtimestamp(inception, timezone.utc).date(),
            "yahoo_category": i.get("category")}


def main() -> None:
    tickers = pd.read_csv(DATA / "funds.csv")["ticker"].tolist()
    old = pd.read_csv(OUT, index_col="ticker") if OUT.exists() else pd.DataFrame()
    rows, failed = [], []
    for t in tickers:
        try:
            rows.append(info(t))
        except Exception:  # Yahoo down or the ticker unknown: keep last time's values
            failed.append(t)
            if t in old.index:
                rows.append({"ticker": t, **old.loc[t].to_dict()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"Saved {OUT}: {len(out)} funds; no fund size for: {out.loc[out['total_net_assets'].isna(), 'ticker'].tolist()}")
    if failed:
        print(f"WARNING: Yahoo had no answer for {failed} (last saved values kept where there were any).")


if __name__ == "__main__":
    main()
