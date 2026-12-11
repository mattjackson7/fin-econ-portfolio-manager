# Data

## Files

| File | What it is | Public? |
| --- | --- | --- |
| `funds.csv` | The fund list: ticker, name, asset class. **Edit this to add or remove funds.** | yes |
| `fund_info.csv` | Fund size, expense ratio, inception date, from Yahoo Finance (`load_fund_info.py`) | yes |
| `universe_overrides.csv` | Corrections to individual funds (e.g. real-estate funds moved to `real_assets`) | yes |
| `universe.csv` | The fund list the models use, built from the above. **Generated: do not edit by hand.** | yes |
| `prices.csv`, `macro.csv`, `factors.csv` | Prices (Yahoo), U.S. macro data and market factors (FRED). **Generated.** | yes |
| `fed_project/` | Pinned copy of the Fed project's rule parameters and history | yes |
| `private/` | **Bloomberg exports. Never committed** (git-ignored) | **no** |

## Bloomberg data stay private

The repo is public, and Bloomberg's terms don't allow redistributing its data, so nothing from Bloomberg is committed. The public files above come from Yahoo Finance and FRED. Bloomberg adds three fields the public build doesn't have: ESG scores (used by the ESG rule), Morningstar ratings and bid-ask spreads (shown only). The models pick them up from either:

1. a Bloomberg export (same columns as before) saved in `data/private/`, which git ignores; or
2. the secret `BLOOMBERG_FUND_DATA`: the export, base64-encoded. Make it in a terminal with `base64 -w0 data/private/bloomberg_etf_data.csv`, copy the output, and add it on GitHub as **both** a Codespaces secret (Settings → Secrets and variables → Codespaces) and an Actions secret (same page, Actions tab). Teammates' Codespaces then get the real ESG scores automatically (after a restart), and so does the weekly job.

Without either (e.g. a public visitor), ESG scores are a stated proxy: ESG-labelled funds (by name) 85, all others 70, so "prefer ESG" means about a third and "require" about two thirds in ESG-labelled funds. `load_universe()` marks which one is in use in the column `esg_source`.

**Older versions of the repo still contain the original Bloomberg file in their history.** Removing it from history needs a history rewrite (see the project lead).

## Updating everything

`python3 data/update_all.py` runs every download below in the right order (a full price refresh keeps dividend adjustments consistent). A GitHub Action runs it every Monday and commits the result; click Sync Changes afterwards. `data/fed_project/` is a pinned copy of the Fed project's rule parameters and history (`load_fed_project.py`; change its COMMIT to take a newer version).

## Adding or changing funds

1. Add a row to `funds.csv` (ticker, name, asset class: Equity, Fixed Income, Commodity or Alternative). If you have Bloomberg data for it, add it to the private export too.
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
- **ESG score** (1–100): Bloomberg's score. Its placeholders (`-999998` and `#N/A Field Not Applicable`) become blank. Treasuries, munis, gold and commodity funds have no score. **This is what the ESG rule uses**: a client who prefers ESG needs a portfolio-average score of at least 75 (the median fund), one who requires it at least 80 (about the top quarter). Funds without a score count at the median. The ESG label is now only used to keep ESG-named funds out of duplicate groups.
- **Duplicates** (`duplicate_of`): funds in the same category with the same ESG label whose daily returns are correlated above 0.99 are the same investment (e.g. SPY, VOO and IVV all track the S&P 500). Each group keeps one fund, the one with the longest price history (then the lowest expense ratio); the others name it in `duplicate_of` and the optimizer and benchmarks skip them. ESG funds are never merged with non-ESG ones. This needs prices, so it is redone by both scripts. Currently 82 funds → 61 used. Look-alikes whose daily correlation is blurred by noise are marked by hand in the overrides (e.g. VTEB = MUB and IAGG = BNDX: monthly correlations 0.99 and 0.98, the same indexes).
- **Reference weight**: total net assets, so bigger funds get a bigger share of their bucket in the reference portfolio. A kept fund carries its whole duplicate group's assets.
- **Overrides**: `universe_overrides.csv` changes one field of one fund, with a reason, e.g. `VNQ,bucket,real_assets,Real estate`. Field `duplicate_of` marks a duplicate by hand (used for the T-bill funds BIL and SGOV, whose tiny daily moves are mostly noise, so correlation misses them); an empty value un-marks one. Overrides for funds not in the data are ignored.
- If Bloomberg renames a column, update `SOURCE_COLUMNS` in `models/universe.py`.

## Prices

`load_prices.py` downloads prices only for funds not already in `prices.csv` and joins them onto the existing dates (a left join), so adding funds never changes existing results or adds dates. `python3 data/load_prices.py --refresh` re-downloads everything; tell the team first, because Yahoo revises past prices slightly.

Funds launched on different dates. Each fund keeps its own history (blank before launch), and a fund enters a backtest once it has a full lookback window of data (2 years by default). Early years have few funds: no bond fund until mid-2004, no gold or real estate until about 2007, and no ESG fund until about 2008 (2 years after launch). Pass `start=` to `walk_forward` for clients that need those; the error message says which limit failed and when.

## Macro data (link to the Fed project)

`python3 data/load_macro.py` downloads the FRED series the Fed project uses (FEDFUNDS, DGS10, PCEPILFE, UNRATE; no API key needed) and saves `macro.csv`: the policy rate, 10-year yield, core PCE inflation over 12 months, and unemployment, at the end of each quarter since 1990. Only finished quarters are kept. FRED revises past data, so tell the team before committing a re-download.

## Rules

- Do not edit `universe.csv` or `prices.csv` by hand.
- Last full price download: 2026-11-29 (81 funds, 2000-01-03 to 2026-11-27). IBIT (iShares Bitcoin Trust, asset class `crypto`, 2024 on) added 2026-12-04 on the same dates.
- A new fund needs a row in `fund_links.csv` too (`tests/test_data.py` checks every fund has one).
- `python3 data/load_factors.py` refreshes `factors.csv` (last: 2026-12-04). FRED keeps only about three years of the high-yield spread.
