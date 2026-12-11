"""Rebuild data/universe.csv from the public fund list (data/funds.csv) and fund facts.

Run from the repo root after adding or changing fund data:
    python3 data/build_universe.py
Then download prices for any new funds:
    python3 data/load_prices.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.universe import FUNDS_FILE, UNIVERSE_FILE, build_universe, summary  # noqa: E402


def main() -> None:
    print(f"Source: {FUNDS_FILE.name} (public), with fund facts from fund_info.csv")
    universe = build_universe()
    universe.to_csv(UNIVERSE_FILE, index=False)
    print(f"Saved {UNIVERSE_FILE}")
    print(summary(universe))


if __name__ == "__main__":
    main()
