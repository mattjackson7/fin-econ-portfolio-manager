"""Compare strategies: run several backtests, summarize them, and stress-test them in crises.

    results = run_backtests(returns, {"Near-retiree": strat_a, "60/40": strat_b}, start="2007-01-01")
    summary_table(results)        # return, volatility, Sharpe, drawdown, CVaR, turnover, funds held
    crisis_table(results)         # how each strategy did in each crisis below
    rebalancing_table(results, returns)   # what rebalancing added vs. holding still in each crisis
    trades_table(results)         # how often each strategy traded, and why

A strategy can also be given as (strategy, {walk_forward options}) to run it with its own
settings, e.g. (strat, {"drift_threshold": 0.05, "shock_threshold": 0.10}).
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models.backtest import walk_forward
from models.metrics import performance_summary, tbill_returns

# Market stress periods: US stock market (S&P 500) peak to trough.
CRISES = {
    "2008 financial crisis": ("2007-10-09", "2009-03-09"),
    "2020 COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 inflation and rate rises": ("2022-01-03", "2022-10-12"),
}
RECOVERY_WINDOW_DAYS = 365  # how long after a crisis to measure the effect of rebalancing


@dataclass
class Backtest:
    returns: pd.Series  # daily portfolio returns, net of costs
    targets: pd.DataFrame  # target weights at each rebalance
    turnover: pd.Series
    reasons: pd.Series = field(default_factory=lambda: pd.Series(dtype=str))  # why each trade happened


# ---- Running ----
_JOBS = {}  # filled before forking worker processes, so strategies need not be picklable


def _run(name):
    returns, strategy, kwargs = _JOBS[name]
    log = []
    port, targets, turnover = walk_forward(returns, strategy, reasons=log, **kwargs)
    why = pd.Series(dict(log), dtype=str, name="reason")
    return name, Backtest(port, targets, turnover, why)


def run_backtests(returns: pd.DataFrame, strategies: dict, parallel: bool = True, **kwargs) -> dict:
    """Takes daily fund returns and {name: strategy or (strategy, options)}; returns
    {name: Backtest}. Extra keyword arguments (start, lookback, rebalance_every, cost_bps,
    drift_threshold, shock_threshold) go to walk_forward for every strategy; a strategy's own
    options override them. Runs in parallel worker processes where the system supports it
    (Linux, e.g. Codespaces)."""
    _JOBS.clear()
    for name, s in strategies.items():
        strategy, own = s if isinstance(s, tuple) else (s, {})
        _JOBS[name] = (returns, strategy, {**kwargs, **own})
    names = list(strategies)
    if parallel and "fork" in mp.get_all_start_methods() and len(names) > 1:
        with ProcessPoolExecutor(mp_context=mp.get_context("fork")) as pool:
            done = dict(pool.map(_run, names))
    else:
        done = dict(map(_run, names))
    return {n: done[n] for n in names}  # keep the given order


# ---- Summaries ----
def summary_table(results: dict, start=None, end=None, risk_free: pd.Series | None = None) -> pd.DataFrame:
    """Takes {name: Backtest}, an optional period and the daily T-bill returns (metrics.tbill_returns; the
    Sharpe ratio is measured against them, or against zero if not given); returns one row per strategy: the
    performance_summary statistics, plus trades and turnover per year (the first purchase not counted;
    turnover = share of the portfolio traded) and the average number of funds held."""
    rows = {}
    for name, bt in results.items():
        r = bt.returns.loc[start:end]
        stats = performance_summary(r, rf=0.0 if risk_free is None else risk_free)
        t = bt.targets.loc[r.index.min():r.index.max()]
        years = len(r) / 252
        later = bt.turnover.loc[t.index].iloc[1:]
        stats["Trades per year"] = len(later) / years
        stats["Turnover per year"] = later.sum() / years
        stats["Funds held (avg)"] = (t > 1e-6).sum(axis=1).mean()
        rows[name] = stats
    return pd.DataFrame(rows).T.rename_axis("Strategy")


def _wealth(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()


def crisis_stats(r: pd.Series, start, end) -> dict:
    """Takes daily returns and a crisis period; returns the loss over the crisis, the worst
    peak-to-trough fall inside it, and the trading days from the crisis start until the
    portfolio was back to its value at the start (NaN if it has not recovered yet)."""
    if r.index.min() > pd.Timestamp(start):
        return {"Crisis return": np.nan, "Max drawdown in crisis": np.nan, "Days to recover": np.nan}
    w = _wealth(r)
    before = w.loc[:start].iloc[-1]
    during = w.loc[start:end]
    after = w.loc[end:]
    back = after.index[after >= before]
    return {
        "Crisis return": during.iloc[-1] / before - 1,
        "Max drawdown in crisis": (during / during.cummax().clip(lower=before) - 1).min(),
        "Days to recover": float(len(w.loc[start:back[0]]) - 1) if len(back) else np.nan,
    }


def crisis_table(results: dict, crises=CRISES) -> pd.DataFrame:
    """Takes {name: Backtest}; returns one row per (crisis, strategy) with crisis_stats."""
    rows = []
    for crisis, (start, end) in crises.items():
        for name, bt in results.items():
            rows.append({"Crisis": crisis, "Strategy": name, **crisis_stats(bt.returns, start, end)})
    return pd.DataFrame(rows).set_index(["Crisis", "Strategy"])


def buy_and_hold(returns: pd.DataFrame, weights: pd.Series, start, end) -> pd.Series:
    """Takes fund returns and starting weights; returns the daily returns of buying those
    weights at `start` and never trading until `end` (weights drift with the market)."""
    r = returns.loc[start:end, weights.index].fillna(0.0)
    value = (1 + r).cumprod().mul(weights, axis=1).sum(axis=1)
    return value.pct_change().fillna(value.iloc[0] - 1)


def rebalancing_table(results: dict, returns: pd.DataFrame, crises=CRISES,
                      after_days=RECOVERY_WINDOW_DAYS) -> pd.DataFrame:
    """Takes {name: Backtest} and fund returns; for each crisis, compares the strategy with
    holding still: the same portfolio it had going into the crisis, never rebalanced, from the
    crisis start until `after_days` calendar days after the trough. The difference is what
    rebalancing during and after the crash added. Like crisis_stats, it is measured from the
    close of the crisis start (the market peak)."""
    rows = []
    for crisis, (start, end) in crises.items():
        stop = pd.Timestamp(end) + pd.Timedelta(days=after_days)
        for name, bt in results.items():
            before = bt.targets.loc[:start]
            if bt.returns.index.min() > pd.Timestamp(start) or before.empty:
                continue
            held = before.iloc[-1]
            held = held[held > 1e-9]
            first = pd.Timestamp(start) + pd.Timedelta(days=1)  # from the close of the peak day
            strat = _wealth(bt.returns.loc[first:stop]).iloc[-1] - 1
            still = _wealth(buy_and_hold(returns, held, first, stop)).iloc[-1] - 1
            rows.append({"Crisis": crisis, "Strategy": name, "With rebalancing": strat,
                         "Holding still": still, "Rebalancing added": strat - still})
    return pd.DataFrame(rows).set_index(["Crisis", "Strategy"])


def trades_table(results: dict) -> pd.DataFrame:
    """Takes {name: Backtest}; returns how many trades each strategy made for each reason
    (scheduled review, shock review, drift rebalance), including the first purchase."""
    counts = {n: bt.reasons.value_counts() for n, bt in results.items()}
    return pd.DataFrame(counts).T.fillna(0).astype(int).rename_axis("Strategy")


def wealth_curves(results: dict, start=None) -> pd.DataFrame:
    """Takes {name: Backtest}; returns growth of $1 for each strategy (one column each)."""
    return pd.DataFrame({n: _wealth(bt.returns.loc[start:]) for n, bt in results.items()})


def to_markdown(df: pd.DataFrame, percent_cols=(), decimals=2) -> str:
    """Takes a table; returns it as a Markdown table (percent_cols shown as percentages)."""
    df = df.reset_index()
    def fmt(col, v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "–"
            return f"{v:.1%}" if col in percent_cols else f"{v:.{decimals}f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(c, v) for c, v in zip(df.columns, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
