"""Rebuild data/universe.csv from the fund-data CSVs in data/.

Run from the repo root after adding or changing fund data:
    python3 data/build_universe.py
Then download prices for any new funds:
    python3 data/load_prices.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.universe import UNIVERSE_FILE, build_universe, find_sources, summary  # noqa: E402


def main() -> None:
    sources = find_sources()
    print("Sources:", ", ".join(p.name for p in sources))
    universe = build_universe(sources)
    universe.to_csv(UNIVERSE_FILE, index=False)
    print(f"Saved {UNIVERSE_FILE}")
    print(summary(universe))


if __name__ == "__main__":
    main()
