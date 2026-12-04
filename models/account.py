"""A client's account as the dashboard shows it: value, holdings, realized performance and the
trades the manager would propose today.

The project has no real brokerage account, so the account is a demo built from a real
backtest: the client's money run by the manager (shock-aware rebalancing, the project's own
rules) since ACCOUNT_START, scaled so that today's value equals the amount the client said they
have. Every past figure therefore comes from actual prices and the manager's actual decisions;
only the dollar amounts are scaled.

    acct = simulate_account(returns, strategy, value_today=120_000)
    acct.values, acct.weights, acct.history
    why = review_due(acct)              # None, or the reason a review or rebalance is due today
    proposed_trades(acct.weights, new_target, why)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.backtest import DRIFT, SCHEDULED, SHOCK, walk_forward

ACCOUNT_START = "2024-01-02"  # first trading day of the demo account
# How the manager rebalances (the shock-aware setting tested in report/run_backtests.py).
MANAGER = {"lookback": 504, "rebalance_every": 63, "drift_threshold": 0.05, "shock_threshold": 0.10,
           "cost_bps": 5.0}
# Reasons shown to the client for a proposed trade.
REASON_TEXT = {SCHEDULED: "quarterly review", SHOCK: "shock review", DRIFT: "drift above 5%"}


@dataclass
class Account:
    values: pd.Series  # account value in dollars, each trading day
    returns: pd.Series  # daily returns, net of trading costs
    weights: pd.Series  # current weights by ticker (after drifting since the last trade)
    target: pd.Series  # target weights set at the last trade
    history: pd.DataFrame  # every trade: date, reason, turnover
    targets: pd.DataFrame  # target weights set at every trade
    last_review: pd.Timestamp  # last scheduled or shock review (not drift trades)
    value_at_last_review: float
    trading_days_since_review: int
    fund_returns: pd.DataFrame  # daily fund returns over the account's life (for holdings' returns)


def simulate_account(returns: pd.DataFrame, strategy, value_today: float, start=ACCOUNT_START,
                     **settings) -> Account:
    """Takes daily fund returns, a strategy (e.g. portfolio.make_client_strategy), the account's
    value today and optional walk_forward settings (default MANAGER); returns the Account."""
    opts = {**MANAGER, **settings}
    log = []
    port, targets, turnover = walk_forward(returns, strategy, start=start, reasons=log, **opts)
    growth = (1 + port).cumprod()
    values = value_today * growth / growth.iloc[-1]

    last_trade = targets.index[-1]
    target = targets.iloc[-1]
    drift = returns.loc[last_trade:].fillna(0.0)
    current = target.copy()
    for _, day in drift.iterrows():  # weights drift from the last trade to today
        gross = float(current @ day)
        current = current * (1 + day) / (1 + gross)

    history = pd.DataFrame(log, columns=["date", "reason"]).set_index("date")
    history["turnover"] = turnover.reindex(history.index)
    reviews = history.index[history["reason"] != DRIFT]
    last_review = reviews[-1]
    i = port.index.get_loc(last_review)
    value_at_review = float(values.iloc[i - 1]) if i > 0 else float(values.iloc[0] / (1 + port.iloc[0]))
    return Account(
        values=values, returns=port, weights=current[current > 1e-9], target=target[target > 1e-9],
        history=history, targets=targets, last_review=last_review, value_at_last_review=value_at_review,
        trading_days_since_review=len(port) - 1 - i, fund_returns=returns.loc[port.index],
    )


def review_due(acct: Account, settings: dict = MANAGER) -> str | None:
    """Takes an Account; returns why the manager would act today, using the same rules as the
    backtest (a review if a quarter has passed or the account fell 10% since the last review; a
    rebalance if 5% of it has drifted from target), or None if nothing is due."""
    if settings.get("rebalance_every") and acct.trading_days_since_review + 1 >= settings["rebalance_every"]:
        return SCHEDULED
    shock = settings.get("shock_threshold")
    if shock is not None and acct.values.iloc[-1] / acct.value_at_last_review - 1 <= -shock:
        return SHOCK
    drift = settings.get("drift_threshold")
    current, target = acct.weights.align(acct.target, fill_value=0.0)
    if drift is not None and 0.5 * (current - target).abs().sum() > drift:
        return DRIFT
    return None


def proposed_trades(current: pd.Series, target: pd.Series, reason: str, min_change: float = 0.001) -> pd.DataFrame:
    """Takes current and target weights and the reason; returns one row per fund whose weight
    would change by at least min_change: current, target, change and the reason (in words)."""
    current, target = current.align(target, fill_value=0.0)
    change = target - current
    keep = change.abs() >= min_change
    out = pd.DataFrame({"current": current[keep], "target": target[keep], "change": change[keep]})
    out["reason"] = REASON_TEXT.get(reason, reason)
    return out.sort_values("change", key=np.abs, ascending=False)


def holding_returns(acct: Account) -> pd.Series:
    """Takes an Account; returns each current holding's price return since it was last bought
    into the portfolio (the last trade at which its target went from zero to positive)."""
    held = acct.targets > 1e-9
    entered = held & ~held.shift(fill_value=False)  # trades where a fund was newly bought
    out = {}
    for t in acct.weights.index:
        since = entered.index[entered[t]][-1] if entered[t].any() else acct.targets.index[0]
        out[t] = float((1 + acct.fund_returns.loc[since:, t].fillna(0.0)).prod() - 1)
    return pd.Series(out)


def period_start(index: pd.DatetimeIndex, period: str) -> pd.Timestamp:
    """Takes the account's dates and a window ("1M", "3M", "YTD", "1Y", "ALL"); returns the
    first date in that window."""
    end = index[-1]
    starts = {"1M": end - pd.DateOffset(months=1), "3M": end - pd.DateOffset(months=3),
              "YTD": pd.Timestamp(end.year, 1, 1), "1Y": end - pd.DateOffset(years=1), "ALL": index[0]}
    if period not in starts:
        raise ValueError(f"Unknown period {period!r}")
    return index[index.searchsorted(max(starts[period], index[0]))]


def period_return(acct: Account, period: str) -> float:
    """Takes an Account and a window; returns the account's return over that window."""
    start = period_start(acct.values.index, period)
    return float((1 + acct.returns.loc[start:]).prod() - 1)
