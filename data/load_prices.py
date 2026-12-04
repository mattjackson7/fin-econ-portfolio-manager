"""Download adjusted daily prices for the funds in data/universe.csv into data/prices.csv.

Run from the repo root, then commit data/prices.csv so everyone shares the same data:
    python3 data/load_prices.py            # only funds not yet in prices.csv
    python3 data/load_prices.py --refresh  # re-download everything (tell the team first)

Funds already in prices.csv are not re-downloaded, so adding funds to the universe does not
change anyone's existing results. Funds removed from the universe are dropped from the file.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.universe import mark_duplicates  # noqa: E402

UNIVERSE = ROOT / "data" / "universe.csv"
PRICES = ROOT / "data" / "prices.csv"
START = "2000-01-01"


def download(tickers: list[str]) -> pd.DataFrame:
    """Takes tickers; returns adjusted (dividends and splits) daily closes, one column each.
    Tickers Yahoo has no data for come back as empty columns."""
    data = yf.download(tickers, start=START, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    return data.reindex(columns=tickers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="re-download every fund")
    args = parser.parse_args()

    tickers = pd.read_csv(UNIVERSE)["ticker"].tolist()
    existing = pd.DataFrame()
    if PRICES.exists() and not args.refresh:
        existing = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    new = [t for t in tickers if t not in existing.columns]

    if new:
        print(f"Downloading {len(new)} funds: {', '.join(new)}")
        fresh = download(new)
        # new funds take the existing dates, so adding a fund never adds days on which only it has
        # a price (the other funds would show zero returns); --refresh moves everyone forward
        prices = fresh if existing.empty else existing.join(fresh, how="left")
    else:
        print("All funds already downloaded. Use --refresh to re-download everything.")
        prices = existing
    prices = prices.reindex(columns=tickers).sort_index()  # universe order; drops removed funds
    prices.index.name = "Date"

    failed = [t for t in tickers if prices[t].dropna().empty]
    prices = prices.drop(columns=failed)
    prices.to_csv(PRICES)
    print(f"Saved {PRICES}: {prices.shape[1]} funds, {prices.index.min().date()} to {prices.index.max().date()}")
    if failed:
        print(f"WARNING: no data from Yahoo for {failed}. Check the tickers in the fund-data file.")
    universe = mark_duplicates(pd.read_csv(UNIVERSE), prices)  # recheck duplicates with new prices
    universe.to_csv(UNIVERSE, index=False)
    print(f"Duplicates (not used by the optimizer): {(universe['duplicate_of'].fillna('') != '').sum()}")
    starts = prices.apply(lambda s: s.first_valid_index())
    late = starts[starts > pd.Timestamp(START) + pd.Timedelta(days=7)].sort_values()
    if len(late):
        print(f"{len(late)} funds start after {START} (newest last):")
        print(late.dt.date.to_string())


if __name__ == "__main__":
    main()
