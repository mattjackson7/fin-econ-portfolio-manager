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
- `rebalancing_settings.csv`, `trades_by_reason.csv`: each client under three rebalancing settings (monthly; shock-aware: quarterly review, immediate review after a 10% fall, trade back when 5% has drifted; shock + macro: also a review when the Fed project's public rule rate has moved 0.5 points), and how often each traded and why
- `watch.md`, `watch.json`: the shock watcher (`report/watch.py`): market fall, the public rule rate, and what each example client's manager would do today

Start date: 2007 for everyone, the first year bond, gold and real-estate funds all have two years of data. Rerun after changing data or models, and commit the results so the report and dashboard match.

Reading the pension: it holds long bonds on purpose to match its liabilities, so its raw return in 2022 looks bad even though its liabilities fell too. Judge it on assets minus liabilities, not raw return.

## Keeping data current

`python3 data/update_all.py` refreshes every dataset in order (fund list, prices, macro data, market factors, the Fed project's rule); `--results` also reruns the backtests, Fed link and shock watcher, and `--robustness` the robustness tables. A GitHub Action (`.github/workflows/update-data.yml`) does the data, results and watcher every Monday, commits them, and opens a GitHub issue if the watcher raises an alert. After it runs, click Sync Changes to get the new data.

## Robustness

`python3 report/robustness.py` (about 1.5 hours; run it in the background) reruns every example client from 2008 with one thing changed at a time, and writes `report/results/robustness.md` and `robustness_runs.csv`:

- **Part 1, does each design choice earn its place?** The full design against versions with historical average returns instead of equilibrium returns, no covariance shrinkage, duplicate funds kept, no 2% minimum position, and no horizon-based equity cap.
- **Part 2, are the results sensitive to the policy numbers?** The equity cap line, the reference portfolio, the estimation window, trading costs, the duplicate threshold and the minimum position, each moved up or down.

Each row shows return, volatility, Sharpe, worst drop, turnover and funds held (averaged over the five clients), the change from the full design, and whether the clients keep the same order from least to most risky. The switches live in `PortfolioSettings` (`models/portfolio.py`); the defaults are the project's design.

## The Fed project's public rule

`models/policy_rule.py` brings the Fed project's rule into this project (parameters from a pinned copy in `data/fed_project/`, inputs from FRED): today's rule rate (5.6% vs the actual 3.75% in Q3 2026), the expected path back to its long-run level (r* + 2, about 3%), and how a data surprise moves the rate (+1 point of inflation: +1.90; +1 point of unemployment: −2.33). Because anyone can compute a public rule, its forecasts are already in market prices: it doesn't predict returns, but it changes what moves them (inflation and jobs data, not Fed meetings). It is used for: macro scenarios where the rule sets the rate response (Fed link tables, the Scenarios page, the assistant); the long-run cash rate in projections and what-ifs (the rule's average over the client's horizon instead of today's T-bill yield); and a macro-review rebalancing trigger tested in the backtests and used by the shock watcher.

## Link to the Federal Reserve project

`python3 report/fed_link.py` (under a minute) writes `report/results/fed_link.md` and CSVs: every fund's estimated sensitivity to the policy rate, 10-year yield, inflation and unemployment, and the immediate impact on each client of Fed scenarios, including the Fed project's rule replacing today's policy rate (3.67% -> 5.61%). Method and its three channels are explained at the top of `models/macro.py`:

1. Rates -> bond funds: regression on quarterly FRED data. The 10-year sensitivities match each fund's duration (TLT about -15.5% per point, IEF -7.4%).
2. Rate surprises -> stocks and real assets: Bernanke and Kuttner (2005), about -4% per surprise 1-point hike, scaled by each fund's market beta. (Our own regression can't be used for stocks: yields and stocks both rise when the economy is strong, so it shows stocks gaining when yields rise.)
3. Inflation and unemployment: regression, only where statistically reliable.

The 10-year yield's response to the policy rate (0.32) and to QE (0.034 per % of GDP) are the Fed project's own estimates, so both projects translate a scenario the same way.

Limitations to state: effects are immediate, linear and one-quarter, not forecasts; QE only works through bond yields here (its effect on stocks is not modelled); few funds have a reliable link to inflation; for the pension, rising yields also shrink its liabilities, which these numbers leave out.

Reference: Bernanke, B. and Kuttner, K. (2005). What explains the stock market's reaction to Federal Reserve policy? Journal of Finance.

## Rules

- Save every figure as a file in `report/figures/` with a descriptive name (for example `efficient_frontier.png`).
- Every scenario shown in the dashboard needs a short written explanation here.
- Keep a running list of references in `report/references.md`.
