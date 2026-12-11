# Figures

Made by `report/make_figures.py` from the files in `report/results/`. Rerun it after regenerating results. 200 dpi PNGs, white background, ready for slides and the report.

## Growth of $1 since 2007

File: `01_growth_of_1_dollar.png`

**Shows:** Value over time of $1 invested in 2007 for each example client and the 60/40 benchmark.

**Takeaway:** $1 became $6.85 for the young professional and $2.31 for the regional pension plan, against $4.41 for 60/40: riskier clients grew more and fell further.

## Risk and return, 2007 to now

File: `02_risk_and_return.png`

**Shows:** Annual return against annual volatility for every example client and the four benchmarks.

**Takeaway:** Clients line up from cautious to bold as intended. Textbook Markowitz returned 6.4% a year with 18.1% volatility and 671% turnover a year.

## Losses through three market crises

File: `03_crisis_losses.png`

**Shows:** Each client's and 60/40's return from the stock market's peak to its trough in 2008, 2020 and 2022.

**Takeaway:** In 2008 the near-retiree lost 22% and the young professional 56%, against 36% for 60/40: losses match each client's risk level.

## What each client holds today

File: `04_allocations.png`

**Shows:** Each example client's current portfolio split into stocks, bonds, real assets and crypto.

**Takeaway:** From mostly bonds for the pension and near-retiree to mostly stocks for the young professional; Young professional: 96% stocks, Near-retiree: 36% stocks, ESG-focused investor: 73% stocks, Regional pension plan: 33% stocks, University endowment: 82% stocks.

## Efficient frontier: young professional

File: `05_efficient_frontier.png`

**Shows:** The young professional's efficient frontier, the individual funds, the capital market line and where their portfolio sits.

**Takeaway:** The portfolio expects 8.7% a year with 18.3% volatility, on the frontier. With equilibrium returns every efficient mix has a similar Sharpe ratio: clients differ in how much risk, not how efficiently.

## Three ways to rebalance

File: `06_rebalancing_settings.png`

**Shows:** Turnover and annual return of each example client under three rebalancing settings.

**Takeaway:** Average over the clients: monthly 12.0 trades and 140% turnover a year for 7.5% a year; shock + macro 6.0 trades and 101% turnover a year for 7.6% a year; shock-aware 4.6 trades and 92% turnover a year for 7.6% a year.

## Does each design choice matter?

File: `07_robustness.png`

**Shows:** Average Sharpe ratio and turnover when one design choice is switched off or one policy number is moved.

**Takeaway:** Equilibrium returns matter most: with historical averages the Sharpe ratio falls from 0.59 to 0.38 and turnover rises from 92% to 311% a year. The reference portfolio is the one policy number that shifts results; the others barely move them.

## How bond funds react to interest rates

File: `08_bond_rate_sensitivity.png`

**Shows:** Each bond fund's estimated return for a 1-point rise in the 10-year Treasury yield.

**Takeaway:** Long Treasuries (TLT) lose about 16% per point and 7-10 year Treasuries (IEF) about 7%, close to their durations: the link to the Fed project rests on this.

## Federal Reserve scenarios and each client

File: `09_fed_scenarios.png`

**Shows:** The estimated immediate effect of each Fed or macro scenario on each example client's portfolio (red = loss).

**Takeaway:** Rate hikes hurt every client, most for stock-heavy ones; under the public rule, an inflation surprise brings a 1.90-point rate rise and real losses, while stagflation's two forces partly cancel.

## The Fed project's rule against the actual Fed

File: `10_public_rule.png`

**Shows:** The rule's rate each quarter since 2000 against the actual fed funds rate, and the rule's expected path from today.

**Takeaway:** Today the rule says 5.63% against the actual 3.75%; with no new shocks it falls to about 3.0% (r* + 2). In 2021-22 it would have raised rates far earlier.
