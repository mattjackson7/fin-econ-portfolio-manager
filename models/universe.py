"""The fund universe: build data/universe.csv from fund-data exports, and load it.

To add funds: add rows to a Bloomberg-format CSV in data/ (or drop a new export with the
same column headers there), then run
    python3 data/build_universe.py
    python3 data/load_prices.py
Every CSV in data/ that has an "ETF Ticker" column is treated as a source.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
UNIVERSE_FILE = DATA_DIR / "universe.csv"
OVERRIDES_FILE = DATA_DIR / "universe_overrides.csv"

# Bloomberg column -> our column. If an export renames a column, fix it here.
SOURCE_COLUMNS = {
    "ETF Ticker": "ticker",
    "ETF Name": "name",
    "Asset Class Focus": "asset_class",
    "HB Fund Overall ESG Pillas Score (1-100)": "esg_score",
    "Total Net Asset": "total_net_assets",
    "Expense Ratio": "expense_ratio",
    "Inception Date": "inception_date",
    "Morningstar Rating (1-5)": "morningstar_rating",
    "Bid-Ask Spread/Liquidity": "bid_ask_spread",
}
REQUIRED = ["ticker", "name", "asset_class"]

# Source asset class -> the bucket the optimizer's asset-class limits use.
BUCKETS = {
    "Equity": "equity",
    "Fixed Income": "bonds",
    "Commodity": "real_assets",
}

# Finer categories, so clients can exclude things in plain terms ("no emerging markets").
# First matching rule wins: (Bloomberg asset class or None for any, name keywords, category).
# Fix individual funds in universe_overrides.csv (field "category").
CATEGORY_RULES = [
    ("Fixed Income", ["Emerging Markets", "International"], "international_bonds"),
    ("Fixed Income", ["High Yield"], "high_yield_bonds"),
    ("Fixed Income", ["Muni", "Tax-Exempt"], "municipal_bonds"),
    ("Fixed Income", ["TIPS"], "inflation_linked_bonds"),
    ("Fixed Income", ["T-Bill", "0-3 Month", "0-1 Year"], "cash_like"),
    ("Fixed Income", ["MBS"], "mortgage_bonds"),
    ("Fixed Income", ["Corporate"], "corporate_bonds"),
    ("Fixed Income", ["Treasury"], "government_bonds"),
    ("Fixed Income", ["Aggregate", "Total Bond"], "aggregate_bonds"),
    (None, ["Gold"], "gold"),
    (None, ["Commodity"], "commodities"),
    (None, ["Real Estate", "REIT"], "real_estate"),
    ("Equity", ["Emerging", "MSCI EM"], "emerging_equity"),
    ("Equity", ["Select Sector"], "sector_equity"),
    ("Equity", ["Clean Energy"], "clean_energy"),
    ("Equity", ["International", "EAFE", "Developed"], "international_equity"),
    ("Equity", [""], "us_equity"),  # any other equity fund
]

# A fund is ESG-labelled if its name contains one of these (case-insensitive).
# Individual funds can be changed in universe_overrides.csv.
ESG_NAME_KEYWORDS = ["ESG", "Fossil Fuel", "Sustainab", "SRI"]

OUTPUT_COLUMNS = [
    "ticker", "name", "asset_class", "bucket", "category", "esg_label", "esg_score", "ref_weight",
    "expense_ratio", "inception_date", "morningstar_rating", "bid_ask_spread", "source",
]


def categorize(name: str, asset_class: str) -> str:
    """Takes a fund's name and asset class; returns its category from CATEGORY_RULES,
    or "other" if no rule matches."""
    for cls, keywords, category in CATEGORY_RULES:
        if cls in (None, asset_class) and any(k.lower() in name.lower() for k in keywords):
            return category
    return "other"


def find_sources(data_dir=DATA_DIR) -> list[Path]:
    """Takes a folder; returns every CSV in it that looks like a fund-data export
    (has an "ETF Ticker" column), sorted by name."""
    found = []
    for path in sorted(Path(data_dir).glob("*.csv")):
        header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
        if "ETF Ticker" in header:
            found.append(path)
    return found


def read_source(path) -> pd.DataFrame:
    """Takes one export file; returns its rows with our column names and cleaned values.

    ESG scores outside 0-100 (Bloomberg uses -999998) or non-numeric ("#N/A ...") become
    missing, and so do other non-numeric numbers."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip()
    df = raw.rename(columns=SOURCE_COLUMNS)
    df = df[[c for c in SOURCE_COLUMNS.values() if c in df.columns]].copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {missing}. Columns found: {list(raw.columns)}. "
                         "Update SOURCE_COLUMNS in models/universe.py.")
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["asset_class"] = df["asset_class"].astype(str).str.strip()
    for col in ["esg_score", "total_net_assets", "expense_ratio", "morningstar_rating", "bid_ask_spread"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "esg_score" in df.columns:
        df.loc[(df["esg_score"] < 0) | (df["esg_score"] > 100), "esg_score"] = np.nan
    if "inception_date" in df.columns:
        df["inception_date"] = pd.to_datetime(df["inception_date"], errors="coerce").dt.date
    df["source"] = Path(path).name
    return df


def apply_overrides(df: pd.DataFrame, overrides_file=OVERRIDES_FILE) -> pd.DataFrame:
    """Takes the universe and an overrides CSV (ticker, field, value, reason); returns the
    universe with those values replaced. Overrides for tickers not in the universe are ignored."""
    if not Path(overrides_file).exists():
        return df
    ov = pd.read_csv(overrides_file, dtype=str).fillna("")
    df = df.set_index("ticker")
    for _, row in ov.iterrows():
        t, field = row["ticker"].strip().upper(), row["field"].strip()
        if t not in df.index:
            continue
        if field not in df.columns:
            raise ValueError(f"universe_overrides.csv: unknown field {field!r} for {t}.")
        value = row["value"].strip()
        df.loc[t, field] = int(value) if field == "esg_label" else value
    return df.reset_index()


def build_universe(sources=None, overrides_file=OVERRIDES_FILE) -> pd.DataFrame:
    """Takes export files (default: every one found in data/); returns the universe table.
    If a ticker appears in several files, the last file (by name) wins."""
    sources = find_sources() if sources is None else sources
    if not sources:
        raise FileNotFoundError("No fund-data CSV with an 'ETF Ticker' column found in data/.")
    df = pd.concat([read_source(p) for p in sources], ignore_index=True)
    dupes = df["ticker"][df["ticker"].duplicated()].unique().tolist()
    if dupes:
        print(f"Note: tickers in more than one file, keeping the last: {dupes}")
        df = df.drop_duplicates("ticker", keep="last")

    unknown = sorted(set(df["asset_class"]) - set(BUCKETS))
    if unknown:
        raise ValueError(f"Unknown asset classes {unknown}. Add them to BUCKETS in models/universe.py.")
    df["bucket"] = df["asset_class"].map(BUCKETS)
    df["category"] = [categorize(n, c) for n, c in zip(df["name"], df["asset_class"])]
    pattern = "|".join(ESG_NAME_KEYWORDS)
    df["esg_label"] = df["name"].str.contains(pattern, case=False, regex=True).astype(int)
    df["ref_weight"] = df.get("total_net_assets")

    df = apply_overrides(df, overrides_file)
    df["esg_label"] = df["esg_label"].astype(int)
    bad = sorted(set(df["bucket"]) - set(BUCKETS.values()))
    if bad:
        raise ValueError(f"Unknown buckets after overrides: {bad}. Use one of {sorted(set(BUCKETS.values()))}.")
    return df.reindex(columns=OUTPUT_COLUMNS)


def load_universe(path=UNIVERSE_FILE) -> pd.DataFrame:
    """Reads universe.csv; returns it indexed by ticker."""
    return pd.read_csv(path, index_col="ticker")


def summary(df: pd.DataFrame) -> str:
    """Takes the universe table; returns a short text summary for checking a build."""
    lines = [f"{len(df)} funds"]
    lines += [f"  {b}: {n}" for b, n in df["bucket"].value_counts().items()]
    for cat, group in df.groupby("category"):
        lines.append(f"  category {cat}: {', '.join(group['ticker'])}")
    lines.append(f"  ESG-labelled: {int(df['esg_label'].sum())} ({', '.join(df.loc[df['esg_label'] == 1, 'ticker'])})")
    no_score = df.loc[df["esg_score"].isna(), "ticker"].tolist()
    lines.append(f"  No ESG score ({len(no_score)}): {', '.join(no_score)}")
    return "\n".join(lines)
