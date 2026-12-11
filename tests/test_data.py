"""Tests for the fund universe build, price handling, and a smoke test on the real data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.backtest import walk_forward
from models.benchmarks import equal_weight
from models.clients import EXAMPLE_INDIVIDUALS, EXAMPLE_INSTITUTIONS
from models.estimation import daily_returns
from models.portfolio import build_portfolio
from models.spec import profile_to_spec
import base64

from models.universe import (
    ESG_PROXY_LABELLED, ESG_PROXY_OTHER, PRIVATE_ENV, PRIVATE_FIELDS, UNIVERSE_FILE, build_universe, load_universe,
    private_fields,
)

ROOT = Path(__file__).resolve().parents[1]

def public_files(tmp_path, rows, sizes=None):
    """Writes a public fund list (ticker, name, asset class) and fund facts; returns their paths."""
    funds = tmp_path / "funds.csv"
    funds.write_text("ticker,name,asset_class\n" + "".join(f"{t},{n},{c}\n" for t, n, c in rows))
    info = tmp_path / "fund_info.csv"
    sizes = sizes or {t: 100.0 for t, _, _ in rows}
    info.write_text("ticker,total_net_assets,expense_ratio,inception_date,yahoo_category\n"
                    + "".join(f"{t},{sizes[t]},0.05,2001-01-02,x\n" for t, _, _ in rows))
    return funds, info


def test_public_build_maps_buckets_labels_and_overrides(tmp_path):
    funds, info = public_files(tmp_path, [("AAA", "Some Stock ETF", "Equity"), ("BBB", "Some Bond ETF", "Fixed Income"),
                                          ("CCC", "Gold Trust", "Commodity"), ("DDD", "Some ESG Aware ETF", "Equity"),
                                          ("EEE", "Real Estate ETF", "Equity"), ("IBIT", "iShares Bitcoin Trust ETF", "Alternative")],
                                {"AAA": 1000, "BBB": 500, "CCC": 200, "DDD": 300, "EEE": 100, "IBIT": 50})
    ov = tmp_path / "ov.csv"
    ov.write_text("ticker,field,value,reason\nEEE,bucket,real_assets,real estate\nZZZ,bucket,bonds,not in universe\n")
    u = build_universe(funds, info, ov, tmp_path / "no_prices.csv").set_index("ticker")
    assert u["bucket"].to_dict() == {"AAA": "equity", "BBB": "bonds", "CCC": "real_assets", "DDD": "equity",
                                     "EEE": "real_assets", "IBIT": "crypto"}
    assert u.loc["IBIT", "category"] == "crypto"
    assert u["esg_label"].to_dict() == {"AAA": 0, "BBB": 0, "CCC": 0, "DDD": 1, "EEE": 0, "IBIT": 0}
    assert u.loc["AAA", "ref_weight"] == 1000  # fund size from the public fund facts
    assert not set(PRIVATE_FIELDS) & set(u.columns)  # nothing from Bloomberg in the committed file


def test_unknown_asset_class_is_a_clear_error(tmp_path):
    funds, info = public_files(tmp_path, [("XXX", "Crypto Fund", "Crypto")])
    with pytest.raises(ValueError, match="Crypto"):
        build_universe(funds, info, tmp_path / "none.csv", tmp_path / "no_prices.csv")


BLOOMBERG = ("ETF Name,ETF Ticker,Morningstar Rating (1-5),HB Fund Overall ESG Pillas Score (1-100),"
             "Total Net Asset,Expense Ratio,Inception Date,Asset Class Focus,Bid-Ask Spread/Liquidity\n"
             "Fund A,AAA,3,70.5,1000,0.03,1/2/2001,Equity,0.01\n"
             "Fund B,BBB,,-999998,500,0.05,1/2/2003,Fixed Income,0.02\n")


def test_private_bloomberg_fields_from_a_file_or_the_secret(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    (private / "export.csv").write_text(BLOOMBERG)
    from_file = private_fields(private, env={})
    assert from_file.loc["AAA", "esg_score"] == 70.5 and np.isnan(from_file.loc["BBB", "esg_score"])  # -999998 -> blank
    encoded = base64.b64encode(BLOOMBERG.encode()).decode()
    from_secret = private_fields(tmp_path / "empty", env={PRIVATE_ENV: f'"{encoded}"'})  # quotes are ignored
    assert from_secret.loc["AAA", "esg_score"] == 70.5
    assert private_fields(tmp_path / "empty", env={}) is None
    assert private_fields(tmp_path / "empty", env={PRIVATE_ENV: "not base64!"}) is None  # a bad secret is ignored


def test_without_bloomberg_esg_scores_are_stated_proxies(tmp_path):
    u = pd.DataFrame({"ticker": ["AAA", "ESGX"], "esg_label": [0, 1], "duplicate_of": ["", ""]})
    path = tmp_path / "universe.csv"
    u.to_csv(path, index=False)
    public = load_universe(path, private=None)
    assert public["esg_score"].to_dict() == {"AAA": ESG_PROXY_OTHER, "ESGX": ESG_PROXY_LABELLED}
    assert public["esg_source"].iloc[0].startswith("proxy")
    with_private = load_universe(path, private=pd.DataFrame({"esg_score": [61.0]}, index=pd.Index(["AAA"], name="ticker")))
    assert with_private.loc["AAA", "esg_score"] == 61.0 and with_private.loc["AAA", "esg_source"] == "bloomberg"


def test_universe_csv_is_up_to_date_with_fund_data():
    """Fails if someone edits the fund data in data/ but forgets to run build_universe.py."""
    built = build_universe().set_index("ticker")
    saved = load_universe()
    assert list(saved.index) == list(built.index), "Run: python3 data/build_universe.py"
    for col in ("bucket", "category", "esg_label"):
        assert saved[col].equals(built[col]), f"{col} out of date. Run: python3 data/build_universe.py"


def test_every_fund_has_a_category():
    u = load_universe()
    assert not (u["category"] == "other").any(), u.index[u["category"] == "other"].tolist()


def test_daily_returns_keeps_history_of_older_funds():
    dates = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.DataFrame({"OLD": np.arange(100, 110.0), "NEW": [np.nan] * 5 + list(range(50, 55))}, index=dates)
    r = daily_returns(prices)
    assert len(r) == 9  # only the first row (no previous price) is dropped
    assert r["NEW"].iloc[:5].isna().all() and r["NEW"].iloc[5:].notna().all()


def test_backtest_adds_fund_once_it_has_full_history():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.01, (600, 2)), columns=["OLD", "NEW"],
                     index=pd.bdate_range("2015-01-01", periods=600))
    r.iloc[:200, 1] = np.nan  # NEW launches at row 200
    port, targets, _ = walk_forward(r, equal_weight, lookback=100, rebalance_every=50)
    assert np.isfinite(port).all()
    assert targets["NEW"].loc[: r.index[299]].eq(0).all()  # not enough history yet
    assert targets["NEW"].loc[r.index[300]:].gt(0).all()


PRICES = Path(UNIVERSE_FILE).with_name("prices.csv")


@pytest.mark.skipif(not PRICES.exists(), reason="no data/prices.csv")
@pytest.mark.parametrize("profile", EXAMPLE_INDIVIDUALS + EXAMPLE_INSTITUTIONS, ids=lambda p: p.name)
def test_example_clients_on_real_data(profile):
    prices = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    window = daily_returns(prices).iloc[-504:]  # last two years
    res = build_portfolio(window, load_universe(), profile_to_spec(profile))
    assert abs(res.weights.sum() - 1) < 1e-6 and (res.weights >= 0).all()


def test_bitcoin_fund_is_its_own_crypto_asset_class():
    assert load_universe().loc["IBIT", "bucket"] == "crypto"


def test_no_bloomberg_data_in_committed_files():
    committed = Path(UNIVERSE_FILE).parent
    assert not (committed / "ETF data.csv").exists()
    assert not set(PRIVATE_FIELDS) & set(pd.read_csv(UNIVERSE_FILE, nrows=0).columns)


def test_every_fund_has_an_official_fact_page():
    links = pd.read_csv(ROOT / "data" / "fund_links.csv", index_col="ticker")
    universe = pd.read_csv(ROOT / "data" / "universe.csv", index_col=0)
    assert set(universe.index) <= set(links.index), set(universe.index) - set(links.index)
    assert links["url"].str.startswith("https://").all() and links["issuer"].notna().all()
    assert not links.index.duplicated().any()
