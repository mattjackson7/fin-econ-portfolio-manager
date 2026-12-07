"""Walk-forward backtest with no look-ahead."""
import numpy as np
import pandas as pd

# Reasons recorded for each trade (see walk_forward's `reasons` argument).
SCHEDULED, SHOCK, DRIFT, MACRO = "scheduled review", "shock review", "drift rebalance", "macro review"


def walk_forward(
    returns: pd.DataFrame,
    strategy,
    lookback: int = 504,
    rebalance_every: int | None = 21,
    cost_bps: float = 5.0,
    start=None,
    drift_threshold: float | None = None,
    shock_threshold: float | None = None,
    reasons: list | None = None,
    review_signal: pd.Series | None = None,
    signal_threshold: float | None = None,
):
    """Backtest a strategy on daily returns.

    On each review day t, strategy(window) sees only the previous `lookback` rows (strictly
    before day t), restricted to funds with no missing returns in that window (so funds join
    once they have `lookback` days of history), and returns target weights as a pd.Series.
    The portfolio trades to those weights, which then drift with market returns. Each trade
    costs cost_bps per unit of absolute weight change (the first one buys the whole portfolio).

    When the manager acts:
        scheduled review: every `rebalance_every` trading days (None = only the first day).
        shock review: when the portfolio has fallen more than `shock_threshold` (e.g. 0.10)
            since the last review, the strategy is re-run at once with the latest data.
        drift rebalance: when more than `drift_threshold` (e.g. 0.05) of the portfolio has
            drifted away from its target (half the total absolute weight difference), it trades
            back to the same target without re-estimating anything.
        macro review: when review_signal (e.g. the Fed project's rule rate as it could have been
            known each day, policy_rule.signal) has moved at least `signal_threshold` since the last
            review: the data now point to different interest rates, so prices and risks have shifted.
    All triggers are off (None) by default, giving plain calendar rebalancing.

    start: optional first trading date. Use it when early years lack funds a strategy needs
    (e.g. no bond fund had `lookback` days of history before mid-2004). Default: as soon as
    `lookback` days are available.
    reasons: optional list; if given, (date, reason) is appended for every trade, with reason
    one of SCHEDULED, SHOCK, MACRO, DRIFT.

    Returns (portfolio_returns, target_weights, turnover):
        portfolio_returns: daily returns net of costs, from the first trading day on
        target_weights: DataFrame of targets, one row per trade date
        turnover: Series of absolute weight change at each trade date
    """
    n_assets = returns.shape[1]
    dates = returns.index
    current = np.zeros(n_assets)
    target = np.zeros(n_assets)
    port, targets, turnover = [], {}, {}
    value, value_at_review = 1.0, 1.0
    signal = None if review_signal is None else review_signal.reindex(returns.index).ffill()
    signal_at_review = None

    first = lookback
    if start is not None:
        first = max(first, int(dates.searchsorted(pd.Timestamp(start))))
    for t in range(first, len(dates)):
        cost, reason = 0.0, None
        if t == first or (rebalance_every and (t - first) % rebalance_every == 0):
            reason = SCHEDULED
        elif shock_threshold is not None and value / value_at_review - 1 <= -shock_threshold:
            reason = SHOCK
        elif (signal is not None and signal_threshold is not None and signal_at_review is not None
              and pd.notna(signal.iloc[t]) and abs(signal.iloc[t] - signal_at_review) >= signal_threshold):
            reason = MACRO
        elif drift_threshold is not None and 0.5 * np.abs(current - target).sum() > drift_threshold:
            reason = DRIFT

        if reason is not None:
            if reason != DRIFT:  # a review: re-estimate with the latest data
                window = returns.iloc[t - lookback : t].dropna(axis=1, how="any")
                target = strategy(window).reindex(returns.columns).fillna(0.0).values
                value_at_review = value
                if signal is not None and pd.notna(signal.iloc[t]):
                    signal_at_review = signal.iloc[t]
            change = np.abs(target - current).sum()
            cost = change * cost_bps / 1e4
            targets[dates[t]] = target
            turnover[dates[t]] = change
            current = target.copy()
            if reasons is not None:
                reasons.append((dates[t], reason))

        day_returns = returns.iloc[t].fillna(0.0).values  # funds not held may be missing
        gross = current @ day_returns
        port.append(gross - cost)
        value *= 1 + gross - cost
        current = current * (1 + day_returns) / (1 + gross)  # weights drift with the market

    port = pd.Series(port, index=dates[first:], name="portfolio")
    targets = pd.DataFrame(targets, index=returns.columns).T
    turnover = pd.Series(turnover, name="turnover")
    return port, targets, turnover
