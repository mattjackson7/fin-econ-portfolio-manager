"""The fund universe: build data/universe.csv from public fund data, and load it.

Public (committed, anyone can see):
    data/funds.csv        ticker, name, asset class of every fund (edit this to add or remove funds)
    data/fund_info.csv    fund size, expense ratio, inception date from Yahoo Finance (load_fund_info.py)
    data/universe.csv     built from the two: bucket, category, ESG label, duplicates, reference weight
Private (never committed; Bloomberg's terms don't allow redistributing its data):
    Bloomberg's ESG scores, Morningstar ratings and bid-ask spreads, from a Bloomberg export in
    data/private/ (git-ignored) or the BLOOMBERG_FUND_DATA secret (the export, base64-encoded), which
    Codespaces and the weekly GitHub Action receive. load_universe() adds them when available;
    without them (a public visitor) ESG scores are a stated proxy from the funds' names.

To add funds: add rows to data/funds.csv, then run python3 data/update_all.py.
"""
import base64
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FUNDS_FILE = DATA_DIR / "funds.csv"
FUND_INFO_FILE = DATA_DIR / "fund_info.csv"
PRIVATE_DIR = DATA_DIR / "private"
PRIVATE_ENV = "BLOOMBERG_FUND_DATA"  # the Bloomberg export, base64-encoded, as a secret
UNIVERSE_FILE = DATA_DIR / "universe.csv"
PRICES_FILE = DATA_DIR / "prices.csv"
OVERRIDES_FILE = DATA_DIR / "universe_overrides.csv"

# Fields that come only from Bloomberg: kept out of every committed file.
PRIVATE_FIELDS = ["esg_score", "morningstar_rating", "bid_ask_spread"]
# Without Bloomberg's scores, ESG-labelled funds (by name) get this proxy score and all others the
# second one: "prefer ESG" (average 75) then means about a third in ESG-labelled funds, "require" (80)
# about two thirds.
ESG_PROXY_LABELLED, ESG_PROXY_OTHER = 85.0, 70.0

# Bloomberg column -> our column (for the private export). If an export renames a column, fix it here.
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

OUTPUT_COLUMNS = [  # public fields only: this file is committed
    "ticker", "name", "asset_class", "bucket", "category", "esg_label",
    "duplicate_of", "ref_weight", "total_net_assets", "expense_ratio", "inception_date",
]


def categorize(name: str, asset_class: str) -> str:
    """Takes a fund's name and asset class; returns its category from CATEGORY_RULES,
    or "other" if no rule matches."""
    for cls, keywords, category in CATEGORY_RULES:
        if cls in (None, asset_class) and any(k.lower() in name.lower() for k in keywords):
            return category
    return "other"


def find_sources(data_dir=PRIVATE_DIR) -> list[Path]:
    """Takes a folder; returns every CSV in it that looks like a Bloomberg export (has an
    "ETF Ticker" column), sorted by name. Used for the private Bloomberg fields."""
    found = []
    for path in sorted(Path(data_dir).glob("*.csv")) if Path(data_dir).exists() else []:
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
        raise ValueError(f"{getattr(path, 'name', 'Bloomberg data')}: missing columns {missing}. Columns found: {list(raw.columns)}. "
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
    df["source"] = Path(path).name if isinstance(path, (str, Path)) else "BLOOMBERG_FUND_DATA secret"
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


def read_public(funds_file=FUNDS_FILE, info_file=FUND_INFO_FILE) -> pd.DataFrame:
    """Takes the public fund list and Yahoo's fund facts; returns them joined, one row per fund."""
    funds = pd.read_csv(funds_file)
    funds["ticker"] = funds["ticker"].astype(str).str.strip().str.upper()
    funds["asset_class"] = funds["asset_class"].astype(str).str.strip()
    dupes = funds["ticker"][funds["ticker"].duplicated()].tolist()
    if dupes:
        print(f"Note: tickers listed twice in {Path(funds_file).name}, keeping the last: {dupes}")
        funds = funds.drop_duplicates("ticker", keep="last")
    if Path(info_file).exists():
        info = pd.read_csv(info_file)
        info["ticker"] = info["ticker"].astype(str).str.upper()
        funds = funds.merge(info[["ticker", "total_net_assets", "expense_ratio", "inception_date"]], on="ticker", how="left")
    for col in ("total_net_assets", "expense_ratio", "inception_date"):
        if col not in funds:
            funds[col] = np.nan
    return funds


def build_universe(funds_file=FUNDS_FILE, info_file=FUND_INFO_FILE, overrides_file=OVERRIDES_FILE,
                   prices_file=PRICES_FILE) -> pd.DataFrame:
    """Takes the public fund list and fund facts; returns the universe table (public fields only):
    bucket, category, ESG label, duplicates and reference weight. If prices exist, duplicates are
    marked (see mark_duplicates); load_prices.py redoes this after downloading."""
    df = read_public(funds_file, info_file)
    unknown = sorted(set(df["asset_class"]) - set(BUCKETS))
    if unknown:
        raise ValueError(f"Unknown asset classes {unknown}. Add them to BUCKETS in models/universe.py.")
    df["bucket"] = df["asset_class"].map(BUCKETS)
    df["category"] = [categorize(n, c) for n, c in zip(df["name"], df["asset_class"])]
    pattern = "|".join(ESG_NAME_KEYWORDS)
    df["esg_label"] = df["name"].str.contains(pattern, case=False, regex=True).astype(int)
    df = apply_overrides(df, overrides_file)
    df["esg_label"] = df["esg_label"].astype(int)
    bad = sorted(set(df["bucket"]) - set(BUCKETS.values()))
    if bad:
        raise ValueError(f"Unknown buckets after overrides: {bad}. Use one of {sorted(set(BUCKETS.values()))}.")
    prices = pd.read_csv(prices_file, index_col=0, parse_dates=True) if Path(prices_file).exists() else pd.DataFrame()
    df = mark_duplicates(df, prices, overrides_file)
    return df.reindex(columns=OUTPUT_COLUMNS)


def private_fields(data_dir=PRIVATE_DIR, env=None) -> pd.DataFrame | None:
    """Returns Bloomberg's ESG score, Morningstar rating and bid-ask spread by ticker, from the
    export(s) in data/private/ or else the BLOOMBERG_FUND_DATA secret; None if neither is there."""
    frames = [read_source(p) for p in find_sources(data_dir)]
    encoded = (os.environ if env is None else env).get(PRIVATE_ENV, "").strip().strip("'\"")
    if not frames and encoded:
        try:
            frames = [read_source(io.BytesIO(base64.b64decode(encoded)))]
        except Exception as e:  # a badly pasted secret shouldn't break the dashboard
            print(f"Warning: couldn't read the {PRIVATE_ENV} secret ({type(e).__name__}); using ESG proxies.")
    if not frames:
        return None
    df = pd.concat(frames).drop_duplicates("ticker", keep="last").set_index("ticker")
    return df.reindex(columns=PRIVATE_FIELDS)


def load_universe(path=UNIVERSE_FILE, private: pd.DataFrame | None | bool = True) -> pd.DataFrame:
    """Reads universe.csv; returns it indexed by ticker (duplicate_of is "" for kept funds), with
    Bloomberg's fields added when the private data are available, else ESG proxy scores.
    The column esg_source says which ("bloomberg" or "proxy (from the fund's name)")."""
    u = pd.read_csv(path, index_col="ticker")
    if "duplicate_of" in u.columns:
        u["duplicate_of"] = u["duplicate_of"].astype(object).fillna("")
    extra = private_fields() if private is True else (private if isinstance(private, pd.DataFrame) else None)
    if extra is not None:
        u = u.drop(columns=[c for c in PRIVATE_FIELDS if c in u.columns]).join(extra, how="left")
        u["esg_source"] = "bloomberg"
    elif "esg_score" not in u.columns:
        u["esg_score"] = np.where(u.get("esg_label", 0) > 0, ESG_PROXY_LABELLED, ESG_PROXY_OTHER)
        u["esg_source"] = "proxy (from the fund's name)"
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
    extra = private_fields()
    lines.append("  Bloomberg fields (private): " + ("not available here; ESG uses name-based proxies" if extra is None
                 else f"available for {extra['esg_score'].notna().sum()} funds' ESG scores"))
    return "\n".join(lines)
