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
from models.universe import UNIVERSE_FILE, build_universe, find_sources, load_universe

ROOT = Path(__file__).resolve().parents[1]

HEADER = ("ETF Name,ETF Ticker,Morningstar Rating (1-5),HB Fund Overall ESG Pillas Score (1-100),"
          "Total Net Asset,Expense Ratio,Inception Date,Asset Class Focus,Bid-Ask Spread/Liquidity\n")


def write(path, rows):
    path.write_text(HEADER + "".join(r + "\n" for r in rows), encoding="utf-8-sig")
    return path


def test_build_cleans_placeholders_maps_buckets_and_applies_overrides(tmp_path):
    src = write(tmp_path / "a.csv", [
        "Some Stock ETF,AAA,3,70.5,1000,0.03,1/2/2001,Equity,0.01",
        "Some Bond ETF,BBB,,-999998,500,0.05,1/2/2003,Fixed Income,0.02",
        "Gold Trust,CCC,3,#N/A Field Not Applicable,200,0.4,1/2/2005,Commodity,0.01",
        "Some ESG Aware ETF,DDD,4,80,300,0.1,1/2/2016,Equity,0.01",
        "Real Estate ETF,EEE,3,60,100,0.12,1/2/2004,Equity,0.01",
    ])
    ov = tmp_path / "ov.csv"
    ov.write_text("ticker,field,value,reason\nEEE,bucket,real_assets,real estate\nZZZ,bucket,bonds,not in universe\n")
    u = build_universe([src], ov).set_index("ticker")
    assert u.loc["AAA", "esg_score"] == 70.5
    assert np.isnan(u.loc["BBB", "esg_score"]) and np.isnan(u.loc["CCC", "esg_score"])
    assert u["bucket"].to_dict() == {"AAA": "equity", "BBB": "bonds", "CCC": "real_assets",
                                     "DDD": "equity", "EEE": "real_assets"}
    assert u["esg_label"].to_dict() == {"AAA": 0, "BBB": 0, "CCC": 0, "DDD": 1, "EEE": 0}
    assert u.loc["AAA", "ref_weight"] == 1000


def test_new_file_adds_funds_and_later_file_wins(tmp_path):
    a = write(tmp_path / "a.csv", ["Fund A,AAA,3,70,1000,0.03,1/2/2001,Equity,0.01"])
    b = write(tmp_path / "b.csv", ["Fund A v2,AAA,3,71,1100,0.03,1/2/2001,Equity,0.01",
                                   "Fund B,BBB,3,60,10,0.03,1/2/2001,Fixed Income,0.01"])
    assert find_sources(tmp_path) == [a, b]
    u = build_universe([a, b], tmp_path / "none.csv").set_index("ticker")
    assert list(u.index) == ["AAA", "BBB"] and u.loc["AAA", "name"] == "Fund A v2"


def test_unknown_asset_class_is_a_clear_error(tmp_path):
    src = write(tmp_path / "a.csv", ["Crypto Fund,XXX,3,50,10,0.9,1/2/2021,Crypto,0.1"])
    with pytest.raises(ValueError, match="Crypto"):
        build_universe([src], tmp_path / "none.csv")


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


def test_bitcoin_fund_is_its_own_crypto_asset_class(tmp_path):
    src = write(tmp_path / "a.csv", ["iShares Bitcoin Trust ETF,IBIT,,,42875,0.25,1/5/2024,Alternative,",
                                     "Fund A,AAA,3,70,1000,0.03,1/2/2001,Equity,0.01"])
    u = build_universe([src], tmp_path / "none.csv").set_index("ticker")
    assert u.loc["IBIT", "bucket"] == "crypto" and u.loc["IBIT", "category"] == "crypto"
    assert load_universe().loc["IBIT", "bucket"] == "crypto"


def test_every_fund_has_an_official_fact_page():
    links = pd.read_csv(ROOT / "data" / "fund_links.csv", index_col="ticker")
    universe = pd.read_csv(ROOT / "data" / "universe.csv", index_col=0)
    assert set(universe.index) <= set(links.index), set(universe.index) - set(links.index)
    assert links["url"].str.startswith("https://").all() and links["issuer"].notna().all()
    assert not links.index.duplicated().any()
