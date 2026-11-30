# Report

Figures, tables, and text for the final written report.

## Report outline

1. Objectives and relevance
2. Research: current portfolio models
3. Methodology: client profile, inputs, optimizer, rebalancing and shock response
4. Evaluation: benchmarks, backtesting, stress testing
5. Dashboard walkthrough and scenarios
6. Limitations and extensions
7. References

## Backtest results

`python3 report/run_backtests.py` (about 8 minutes) backtests every example client and the four benchmarks (60/40, equal weight, minimum variance, Markowitz) on real data and writes `report/results/`:

- `results.md`: all tables, ready to paste
- `summary_from_2007.csv`: return, volatility, Sharpe, drawdown, CVaR, turnover, funds held
- `crises.csv`: each strategy in the 2008, 2020 and 2022 market falls (loss, worst drop, days to recover)
- `rebalancing_effect.csv`: what rebalancing during and after each crisis added versus holding still
- `growth_of_1_dollar.csv`: daily value of $1 for each strategy, for charts

Start date: 2007 for everyone, the first year bond, gold and real-estate funds all have two years of data. Rerun after changing data or models, and commit the results so the report and dashboard match.

Reading the pension: it holds long bonds on purpose to match its liabilities, so its raw return in 2022 looks bad even though its liabilities fell too. Judge it on assets minus liabilities, not raw return.

## Rules

- Save every figure as a file in `report/figures/` with a descriptive name (for example `efficient_frontier.png`).
- Every scenario shown in the dashboard needs a short written explanation here.
- Keep a running list of references in `report/references.md`.
