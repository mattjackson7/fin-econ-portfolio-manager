# Data

## Files

| File | What it is | Edited by |
| --- | --- | --- |
| `ETF data.csv` | Fund data exported from Bloomberg (one row per ETF) | Hand / Bloomberg export |
| `universe_overrides.csv` | Corrections to individual funds (e.g. real-estate funds moved to `real_assets`) | Hand |
| `universe.csv` | The fund list the models use. **Generated: do not edit by hand.** | `build_universe.py` |
| `prices.csv` | Adjusted daily prices from Yahoo Finance. **Generated: do not edit by hand.** | `load_prices.py` |

## Adding or changing funds

1. Add rows to `ETF data.csv`, or save a new Bloomberg export with the **same column headers** anywhere in `data/`. Every CSV in `data/` with an `ETF Ticker` column is read. If a ticker appears in two files, the file later in alphabetical order wins.
2. Rebuild the fund list, then download prices for the new funds only. Run from the project folder in the Codespace terminal (Terminal > New Terminal):

   ```
   cd /workspaces/YOUR-REPO-NAME
   python3 data/build_universe.py
   python3 data/load_prices.py
   ```

   Use your actual repo name in place of `YOUR-REPO-NAME`.
3. Check the summaries both scripts print (bucket counts, ESG funds, funds with no Yahoo data), run `python3 -m pytest`, then commit `universe.csv`, `prices.csv` and your source file, and Sync Changes.

A test fails if someone edits the fund data but forgets step 2, so the two never drift apart.

## How `universe.csv` is built

`models/universe.py` does the work. The rules live at the top of that file:

- **Bucket** (used for each client's asset-class limits): `Equity` → `equity`, `Fixed Income` → `bonds`, `Commodity` → `real_assets`. A new asset class in the data stops the build with a message saying where to add it.
- **Category** (finer, for client exclusions such as "no emerging markets"): from keyword rules on the fund name in `CATEGORY_RULES`, e.g. names with "Select Sector" → `sector_equity`. A fund no rule matches gets `other`, and a test flags it.
- **ESG label** (1 or 0): 1 if the fund name contains "ESG", "Fossil Fuel", "Sustainab" or "SRI". Currently 9 funds.
- **ESG score** (1–100): Bloomberg's score. Its placeholders (`-999998` and `#N/A Field Not Applicable`) become blank. Treasuries, munis, gold and commodity funds have no score.
- **Reference weight**: total net assets, so bigger funds get a bigger share of their bucket in the reference portfolio.
- **Overrides**: `universe_overrides.csv` changes one field of one fund, with a reason, e.g. `VNQ,bucket,real_assets,Real estate`. Overrides for funds not in the data are ignored.
- If Bloomberg renames a column, update `SOURCE_COLUMNS` in `models/universe.py`.

## Prices

`load_prices.py` downloads prices only for funds not already in `prices.csv`, so adding funds never changes existing results. `python3 data/load_prices.py --refresh` re-downloads everything; tell the team first, because Yahoo revises past prices slightly.

Funds launched on different dates. Each fund keeps its own history (blank before launch), and a fund enters a backtest once it has a full lookback window of data (2 years by default). Early years have few funds: no bond fund until mid-2004, no gold or real estate until about 2007, and no ESG fund until about 2008 (2 years after launch). Pass `start=` to `walk_forward` for clients that need those; the error message says which limit failed and when.

## Rules

- Do not edit `universe.csv` or `prices.csv` by hand.
- Last full price download: 2026-11-29 (81 funds, 2000-01-03 to 2026-11-27).
