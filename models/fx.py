"""Currency exposure and the optimal hedge ratio, for a U.S. (dollar-based) investor.

Every fund in the universe trades in U.S. dollars, but funds that hold foreign shares or bonds
(VXUS, EFA, EEM, ...) still move with foreign currencies: when the dollar falls, their foreign
holdings are worth more dollars. Funds that hedge their currency (BNDX, IAGG) or hold dollar
bonds (EMB) barely move with it. We measure this from the data rather than from labels.

Foreign-currency return: the change in value, in dollars, of a basket of foreign currencies,
from FRED's broad dollar index D (data/factors.csv):  r_fx = D[t-1] / D[t] - 1.
Weekly (Friday to Friday) returns, so different closing times of currency and fund prices
don't matter, over the last YEARS years.

Two sensitivities per fund, both from least squares:
    total beta   b_i = Cov(r_i, r_fx) / Var(r_fx)
    currency exposure  e_i: the r_fx coefficient in  r_i = a + c1 r_US stocks + c2 r_US bonds + e_i r_fx
                 (SPY and AGG stand for the U.S. markets). This is the currency translation in the fund
                 itself: about 1 for an unhedged foreign stock fund, about 0 for U.S. and hedged funds.
For the portfolio (weights w):
    h* = Cov(r_p, r_fx) / Var(r_fx) = sum_i w_i b_i     the minimum-variance hedge ratio: selling h*
         dollars of foreign currency forward per dollar of portfolio leaves the least variance
    E  = sum_i w_i e_i                                  the currency exposure
h* is usually larger than E for a U.S. investor because the dollar tends to rise when stocks fall
(a "safe haven"), so selling extra foreign currency also offsets some stock-market risk. The
report splits h* into E (hedging the currency you hold) and h* - E (the safe-haven part, which
relies on a correlation that can change). Volatility after hedging h:
    Var(r_p - h r_fx) = Var(r_p) - 2h Cov(r_p, r_fx) + h^2 Var(r_fx).
Hedging costs (or earns) roughly the gap between U.S. and foreign short-term interest rates; that
carry is not modelled here.

    report = exposure(weights, prices, load_factors()["dollar"], universe)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FACTORS_FILE = Path(__file__).resolve().parents[1] / "data" / "factors.csv"
YEARS = 5
MIN_WEEKS = 52  # a fund needs a year of weekly returns to be measured
WEEKS_PER_YEAR = 52
FOREIGN_CATEGORIES = ("international_equity", "emerging_equity", "international_bonds")


def load_factors(path=FACTORS_FILE) -> pd.DataFrame:
    """Reads data/factors.csv (made by data/load_factors.py); returns daily levels by date."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def weekly(levels: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Takes daily price levels; returns Friday-to-Friday returns."""
    return levels.resample("W-FRI").last().pct_change(fill_method=None).iloc[1:]


def currency_returns(dollar: pd.Series) -> pd.Series:
    """Takes the dollar index (daily); returns the weekly return of foreign currencies in dollars."""
    d = dollar.dropna().resample("W-FRI").last()
    return (d.shift(1) / d - 1).iloc[1:].rename("fx")


def _window(returns: pd.DataFrame | pd.Series, years: int):
    return returns.loc[returns.index.max() - pd.DateOffset(years=years):]


MARKETS = ("SPY", "AGG")  # stand for U.S. stocks and U.S. bonds in the currency-exposure regression


def fund_betas(prices: pd.DataFrame, dollar: pd.Series, years: int = YEARS) -> pd.DataFrame:
    """Takes daily fund prices (including SPY and AGG) and the dollar index; returns each fund's
    total currency beta, its currency exposure (holding U.S. stocks and bonds fixed), the t-statistic
    of the exposure, and the weeks used. Funds with fewer than MIN_WEEKS weeks are left out."""
    fx = _window(currency_returns(dollar), years)
    r = weekly(prices).reindex(fx.index)
    markets = weekly(prices[list(MARKETS)]).reindex(fx.index) if set(MARKETS) <= set(prices.columns) else None
    out = {}
    for t in r.columns:
        data = pd.concat([r[t].rename("y"), fx] + ([markets.add_prefix("m_")] if markets is not None else []),
                         axis=1).dropna()
        n = len(data)
        if n < MIN_WEEKS:
            continue
        x, y = data["fx"].values, data["y"].values
        total = float(np.cov(y, x)[0, 1] / np.var(x, ddof=1))
        cols = ["fx"] + [c for c in data.columns if c.startswith("m_") and c != f"m_{t}"]
        if t in MARKETS:  # a market fund is its own regressor: no currency beyond itself
            out[t] = {"total_beta": total, "exposure": 0.0, "t_stat": np.nan, "weeks": n}
            continue
        X = np.column_stack([np.ones(n), data[cols].values])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        se = np.sqrt(np.diag((resid @ resid) / (n - X.shape[1]) * np.linalg.pinv(X.T @ X)))
        out[t] = {"total_beta": total, "exposure": float(coef[1]),
                  "t_stat": float(coef[1] / se[1]) if se[1] > 0 else np.nan, "weeks": n}
    return pd.DataFrame(out).T


def exposure(weights: pd.Series, prices: pd.DataFrame, dollar: pd.Series, universe: pd.DataFrame,
             years: int = YEARS) -> dict:
    """Takes portfolio weights, daily fund prices, the dollar index and the universe; returns the
    portfolio's currency exposure, the minimum-variance hedge ratio split into its currency and
    safe-haven parts, volatility unhedged / hedging the exposure / at the optimal hedge, each fund's
    figures and plain-English lines."""
    w = (weights[weights > 0] / weights[weights > 0].sum())
    cols = list(dict.fromkeys(list(w.index) + [m for m in MARKETS if m in prices.columns]))
    betas = fund_betas(prices[cols], dollar, years).reindex(w.index)
    missing = betas.index[betas["total_beta"].isna()].tolist()
    betas = betas.fillna({"total_beta": 0.0, "exposure": 0.0})
    hedge_ratio = float(w @ betas["total_beta"])
    currency = float(w @ betas["exposure"])

    fx = _window(currency_returns(dollar), years)
    common = pd.concat([weekly(prices[w.index]).reindex(fx.index), fx], axis=1).dropna()
    rp, rfx = common[w.index] @ w, common["fx"]
    var_p, var_fx, cov = float(rp.var()), float(rfx.var()), float(np.cov(rp, rfx)[0, 1])

    def vol(h):  # annual volatility after selling h of foreign currency forward
        return float(np.sqrt(max(var_p - 2 * h * cov + h * h * var_fx, 0.0) * WEEKS_PER_YEAR))

    category = universe["category"].reindex(w.index)
    foreign_share = float(w[category.isin(FOREIGN_CATEGORIES)].sum())
    lines = [f"Weekly returns over {len(common)} weeks to {fx.index[-1].date()}."]
    if abs(currency) < 0.005 and foreign_share == 0:
        lines.append("Almost nothing here is in foreign currency, so a currency hedge would mainly be a bet on the "
                     "dollar rising in a stock-market fall.")
    else:
        lines.append(f"{foreign_share:.0%} of the portfolio is in funds that hold foreign markets; together they move "
                     f"like {currency:.0%} of the portfolio held in foreign currency.")
    lines.append(f"The minimum-variance hedge sells foreign currency worth {hedge_ratio:.0%} of the portfolio forward: "
                 f"{currency:.0%} offsets the currency you hold, and {hedge_ratio - currency:.0%} relies on the dollar "
                 f"tending to rise when stocks fall.")
    lines.append(f"Volatility: {vol(0):.1%} a year unhedged, {vol(currency):.1%} hedging the currency you hold, "
                 f"{vol(hedge_ratio):.1%} at the minimum-variance hedge.")
    if missing:
        lines.append(f"Too little history to measure {', '.join(missing)}; counted as no currency exposure.")
    return {"hedge_ratio": hedge_ratio, "currency_exposure": currency, "safe_haven_part": hedge_ratio - currency,
            "foreign_share": foreign_share, "correlation": float(np.corrcoef(rp, rfx)[0, 1]),
            "volatility": vol(0), "volatility_currency_hedged": vol(currency), "volatility_min_variance": vol(hedge_ratio),
            "weeks": len(common), "as_of": fx.index[-1].date(),
            "by_fund": pd.DataFrame({"weight": w, "total_beta": betas["total_beta"], "exposure": betas["exposure"]}),
            "explanation": lines}
