# Models

| File | What it does | Owner |
| --- | --- | --- |
| `intake.py` | Every variable collected from a client (survey/chat/form), the risk questionnaire and its scoring, validation, conversion to a profile, and `questions_for_portfolio()` (everything still needed, to ask at once) | [Name] |
| `personal.py` | Optional personal details (account type and its contribution limit, dependents, assets outside the account, withdrawals in the next 36 months, capacity for loss, dividend reinvestment): each left blank changes nothing; given, each tilts the plan slightly. Money due in the next 3 years is held in bonds and counted once (a 36-month total includes the goals due then; a short-notice reserve is held, not spent); municipal bonds are left out of tax-sheltered accounts. Contribution limits for 2026-2027 (update each November) | [Name] |
| `risk.py` | Risk aversion measured from answers of any kind (bad-year loss, stock share, self-rating, certainty equivalent, sure gain or bet...), each by a formula; settled by two that agree or any three. "I'd take the sure thing" is a preference (`bet_preference`), not a certainty equivalent | [Name] |
| `whatif.py` | Any what-if: change anything about a copy of the plan (including savings pauses and crashes at any age) and compare, or solve for the input that makes a goal affordable | [Name] |
| `clients.py` | Survey outputs: individual and institutional client profiles | [Name] |
| `goals.py` | Client goals as cash flows; horizon, funded ratio, required return | [Name] |
| `spec.py` | Policy rules turning a profile into a `PortfolioSpec` (all judgment calls in one place) | [Name] |
| `portfolio.py` | Builds a client's portfolio from returns and its spec, with an explanation | [Name] |
| `universe.py` | Builds `data/universe.csv` from fund-data exports; loads it (see `data/README.md`) | [Name] |
| `estimation.py` | Returns, expected returns (historical and equilibrium), shrinkage covariance | [Name] |
| `optimizer.py` | Mean-variance (optionally vs. liabilities) and minimum-variance with weight cap, ESG minimum and asset-class bounds | [Name] |
| `benchmarks.py` | Equal weight, 60/40, Markowitz, minimum variance | [Name] |
| `backtest.py` | Walk-forward backtest with transaction costs and no look-ahead; calendar reviews plus optional shock reviews (after a set fall) and drift rebalancing, with the reason for every trade | [Name] |
| `policy_rule.py` | The Fed project's public interest-rate rule: today's rule rate, its expected path, how data surprises move it, and the rule rate as known each day (for macro reviews) | [Name] |
| `macro.py` | Link to the Fed project: each fund's sensitivity to the policy rate, 10-year yield, inflation and unemployment, and the impact of Fed scenarios on a client's portfolio. Bond funds' rate sensitivity comes from their published duration and the yield curve's response to a surprise rate change (Kuttner 2001) | [Name] |
| `account.py` | Demo account for the dashboard: the client's money run by the manager since 2024 (a real backtest, scaled to today's value), holdings' returns, and the trades due today | [Name] |
| `frontier.py` | Efficient frontier within a client's limits, its minimum-variance and tangency (best Sharpe) portfolios, each fund's point, and any portfolio's expected return, volatility and Sharpe | [Name] |
| `projection.py` | Simulated growth (median and likely range) and the chance of meeting each goal, in today's dollars | [Name] |
| `evaluate.py` | Runs many backtests (in parallel), summary tables, crisis stress tests, and what rebalancing added vs. holding still | [Name] |
| `metrics.py` | Return, volatility, Sharpe, max drawdown, CVaR | [Name] |
| `rates.py` | The risk-free rate: today's 3-month Treasury bill yield from FRED (DGS3MO), or the last fed funds rate in `macro.csv` if offline | [Name] |
| `risk_measures.py` | Value at risk and expected shortfall (CVaR): historical simulation of today's weights, and the normal (variance-covariance) method | [Name] |
| `shocks.py` | Scenario engine: shocks to rates, inflation, unemployment, stocks, oil, the dollar, credit spreads and bitcoin (macro and market channels, with typical co-movements), and replays of past crises | [Name] |
| `fx.py` | Currency exposure for a U.S. investor and the minimum-variance hedge ratio | [Name] |

## How a client's portfolio is built

```
survey/chat -> intake variables                         (intake.py: set_values, missing)
       -> IndividualProfile / InstitutionalProfile      (intake.to_profile; clients.py, goals.py)
       -> PortfolioSpec                                  (spec.py: profile_to_spec)
       -> weights + explanation                          (portfolio.py: build_portfolio)
```

`make_client_strategy(universe, spec)` wraps this for `backtest.walk_forward`.

These are working starting points, not final choices. The final models will follow the course material. Each file exposes plain functions with documented inputs and outputs, so the dashboard can call them without knowing the internals.

## Running the tests

Run this full sequence from the project folder in the Codespace terminal:

```
cd /workspaces/YOUR-REPO-NAME
python3 -m pytest
```

Use your actual repo name in place of `YOUR-REPO-NAME`. All tests should pass before you commit changes to `models/`.
