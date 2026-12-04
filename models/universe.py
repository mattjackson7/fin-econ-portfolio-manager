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
PRICES_FILE = DATA_DIR / "prices.csv"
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
    "Alternative": "crypto",  # bitcoin and other digital-asset funds (IBIT)
}

# Finer categories, so clients can exclude things in plain terms ("no emerging markets").
# First matching rule wins: (Bloomberg asset class or None for any, name keywords, category).
# Fix individual funds in universe_overrides.csv (field "category").
CATEGORY_RULES = [
    (None, ["Bitcoin", "Ether", "Crypto"], "crypto"),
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

# Duplicates: funds in the same category with the same ESG label whose daily returns are
# correlated above this are treated as one investment, and only one of them is used.
DUPLICATE_CORRELATION = 0.99
MIN_OVERLAP_DAYS = 252  # need at least a year of shared history to call two funds duplicates

OUTPUT_COLUMNS = [
    "ticker", "name", "asset_class", "bucket", "category", "esg_label", "esg_score",
    "duplicate_of", "ref_weight", "total_net_assets", "expense_ratio", "inception_date", "morningstar_rating", "bid_ask_spread", "source",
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
        if t not in df.index or field == "duplicate_of":  # duplicate_of is applied in mark_duplicates
            continue
        if field not in df.columns:
            raise ValueError(f"universe_overrides.csv: unknown field {field!r} for {t}.")
        value = row["value"].strip()
        df.loc[t, field] = int(value) if field == "esg_label" else value
    return df.reset_index()


def mark_duplicates(df: pd.DataFrame, prices: pd.DataFrame, overrides_file=OVERRIDES_FILE,
                    threshold: float = DUPLICATE_CORRELATION) -> pd.DataFrame:
    """Takes the universe table and daily prices; returns the table with `duplicate_of` set.

    Two funds are linked if they share a category and ESG label and their daily returns are
    correlated above DUPLICATE_CORRELATION; linked funds (directly or through each other) form
    a group. Each group keeps one fund: the longest price history, then the lowest expense
    ratio. The others get duplicate_of = the kept fund and are not used by the optimizer. The
    kept fund's ref_weight becomes the whole group's assets, so the reference portfolio still
    reflects how big that kind of investment is. Funds without prices are left unmarked.
    Overrides with field duplicate_of then add or remove duplicates by hand (e.g. T-bill funds,
    whose tiny daily moves are mostly noise, so correlation misses them)."""
    df = df.copy()
    df["duplicate_of"] = ""
    df["ref_weight"] = df["total_net_assets"]
    tickers = [t for t in df["ticker"] if t in prices.columns and prices[t].notna().any()]
    if len(tickers) < 2:
        return df
    returns = prices[tickers].ffill(limit=5).pct_change(fill_method=None)
    corr = returns.corr(min_periods=MIN_OVERLAP_DAYS)
    info = df.set_index("ticker")
    first_date = prices[tickers].apply(lambda s: s.first_valid_index())

    parent = {t: t for t in tickers}  # union-find: link funds into groups

    def root(t):
        while parent[t] != t:
            t = parent[t]
        return t

    for i, a in enumerate(tickers):
        for b in tickers[i + 1:]:
            same_kind = (info.loc[a, "category"] == info.loc[b, "category"]
                         and info.loc[a, "esg_label"] == info.loc[b, "esg_label"])
            if same_kind and corr.loc[a, b] > threshold:
                parent[root(b)] = root(a)

    groups = {}
    for t in tickers:
        groups.setdefault(root(t), []).append(t)
    df = df.set_index("ticker")
    for members in groups.values():
        if len(members) > 1:
            keep = min(members, key=lambda t: (first_date[t], info.loc[t, "expense_ratio"], -info.loc[t, "total_net_assets"]))
            df.loc[[t for t in members if t != keep], "duplicate_of"] = keep

    if Path(overrides_file).exists():
        ov = pd.read_csv(overrides_file, dtype=str).fillna("")
        for _, row in ov[ov["field"].str.strip() == "duplicate_of"].iterrows():
            t, keep = row["ticker"].strip().upper(), row["value"].strip().upper()
            if t in df.index and (keep == "" or keep in df.index):
                df.loc[t, "duplicate_of"] = keep
    # a kept fund represents its whole group's assets in the reference portfolio
    for keep, group in df[df["duplicate_of"] != ""].groupby("duplicate_of"):
        df.loc[keep, "ref_weight"] = df.loc[keep, "total_net_assets"] + group["total_net_assets"].sum()
    return df.reset_index()


def build_universe(sources=None, overrides_file=OVERRIDES_FILE, prices_file=PRICES_FILE) -> pd.DataFrame:
    """Takes export files (default: every one found in data/); returns the universe table.
    If a ticker appears in several files, the last file (by name) wins. If prices exist,
    duplicates are marked (see mark_duplicates); load_prices.py redoes this after downloading."""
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
    if "total_net_assets" not in df.columns:
        df["total_net_assets"] = np.nan

    df = apply_overrides(df, overrides_file)
    df["esg_label"] = df["esg_label"].astype(int)
    bad = sorted(set(df["bucket"]) - set(BUCKETS.values()))
    if bad:
        raise ValueError(f"Unknown buckets after overrides: {bad}. Use one of {sorted(set(BUCKETS.values()))}.")
    prices = pd.read_csv(prices_file, index_col=0, parse_dates=True) if Path(prices_file).exists() else pd.DataFrame()
    df = mark_duplicates(df, prices)
    return df.reindex(columns=OUTPUT_COLUMNS)


def load_universe(path=UNIVERSE_FILE) -> pd.DataFrame:
    """Reads universe.csv; returns it indexed by ticker (duplicate_of is "" for kept funds)."""
    u = pd.read_csv(path, index_col="ticker")
    if "duplicate_of" in u.columns:
        u["duplicate_of"] = u["duplicate_of"].fillna("")
    return u


def summary(df: pd.DataFrame) -> str:
    """Takes the universe table; returns a short text summary for checking a build."""
    lines = [f"{len(df)} funds"]
    lines += [f"  {b}: {n}" for b, n in df["bucket"].value_counts().items()]
    for cat, group in df.groupby("category"):
        lines.append(f"  category {cat}: {', '.join(group['ticker'])}")
    lines.append(f"  ESG-labelled: {int(df['esg_label'].sum())} ({', '.join(df.loc[df['esg_label'] == 1, 'ticker'])})")
    dup = df[df["duplicate_of"].fillna("") != ""]
    for keep, group in dup.groupby("duplicate_of"):
        lines.append(f"  duplicates: kept {keep}, dropped {', '.join(group['ticker'])}")
    lines.append(f"  Funds the optimizer uses: {len(df) - len(dup)}")
    no_score = df.loc[df["esg_score"].isna(), "ticker"].tolist()
    lines.append(f"  No ESG score ({len(no_score)}): {', '.join(no_score)}")
    return "\n".join(lines)
