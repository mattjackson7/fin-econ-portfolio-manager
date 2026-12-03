# AI Portfolio Manager

An automated portfolio manager that turns a client's profile (wealth, risk tolerance, horizon, ESG preference, constraints) into an allocation over a universe of ETFs, rebalances after market shocks, and is compared with benchmark portfolios. Built for [course name] at Western University. Here "AI" means an automated, rule-driven program that makes and explains investment decisions.

## Team

| Name | GitHub | Owns |
| --- | --- | --- |
| [Name] | [username] | [e.g. research and survey] |
| [Name] | [username] | [e.g. client profiles and objective] |
| [Name] | [username] | [e.g. inputs and optimizer] |
| [Name] | [username] | [e.g. backtesting and stress tests] |
| Mason Walton | H4xWow | Dashboard |

## Project layout

- `app/` Streamlit dashboard. `Home.py` is the entry page. To add pages, create `app/pages/` and put one file per page in it.
- `models/` Client intake and profiles, policy rules, fund universe, estimation, optimizer, portfolio construction, benchmarks, backtest, evaluation, metrics, and the link to the Fed project. See `models/README.md`.
- `data/` Fund data from Bloomberg, the generated fund list (`universe.csv`), prices (`prices.csv`), U.S. macro data (`macro.csv`) and the scripts that build them. See `data/README.md`.
- `tests/` Automated checks for the model code (`python3 -m pytest`).
- `report/` Scripts that produce the result tables (`run_backtests.py`, `fed_link.py`), the results in `report/results/`, and figures and text for the written report.
- `.devcontainer/` Settings that set up the Codespace automatically.

## How the manager works

1. **Intake.** The client's answers (age, savings, goals, risk questions, ESG preference, exclusions) are stored as the variables in `models/intake.py`.
2. **Profile and rules.** `models/spec.py` turns them into a `PortfolioSpec`: risk aversion (from the risk questions, lowered if the goals can't afford a large loss), asset-class limits (equity capped by the time until the money is needed), single-fund cap, ESG minimum score and exclusions. Each rule records a one-sentence reason.
3. **Portfolio.** `models/portfolio.py` estimates risk (Ledoit-Wolf covariance) and expected returns (equilibrium returns: those that make a standard 60/35/5 portfolio optimal), then solves mean-variance under the client's limits. Duplicate funds are skipped and positions under 2% dropped. The result comes with an explanation of which limits shaped it.
4. **Rebalancing.** In the shock-aware setting the manager reviews each portfolio every quarter, and also immediately when it has fallen 10% since the last review (a market shock), and trades back to target if 5% of it has drifted. `models/backtest.py` supports this and plain calendar rebalancing.
5. **Evaluation.** Backtests from 2007 against 60/40, equal weight, minimum variance and Markowitz, plus the 2008, 2020 and 2022 crises (`report/run_backtests.py`).
6. **Link to the Fed project.** Each fund's sensitivity to the policy rate, 10-year yield, inflation and unemployment, and the immediate effect of Fed scenarios on each client (`models/macro.py`, `report/fed_link.py`).

## Getting started (Codespaces)

1. Accept the repo invitation you received by email.
2. On the repo page click **Code**, then the **Codespaces** tab, then **Create codespace on main**.
3. Wait for the editor to open. The dashboard preview should appear. If not, open the **Ports** tab and click the globe icon next to port 8501.
4. Edit your own files. Saving a file refreshes the dashboard.

## Saving your work

1. Click the **Source Control** icon in the left sidebar.
2. Type a short message describing what you changed.
3. Click **Commit**, then **Sync Changes**.

Do this before you start working and again before you close the Codespace.

## Team rules

- Only edit the files you own. If you need a change in someone else's file or in a shared file such as `requirements.txt`, message the owner.
- If Sync Changes reports a conflict, stop and message [your name]. Do not try to fix it yourself.
- Never put passwords or API keys in files.
- Every function needs a short docstring saying what it takes in and what it returns.

## Function conventions

Every function has a docstring saying what it takes and returns; the ones below are the ones the dashboard and the chat need.

**A strategy** takes a DataFrame of daily returns (the past window only) and returns target weights as a `pd.Series` indexed by ticker, long-only and summing to 1. Client portfolios (`make_client_strategy`) and all benchmarks follow this shape, so `walk_forward` can backtest any of them. Expected returns and covariances given to the optimizer are annualized; weights and returns are fractions (0.05 = 5%).

**Building a client's portfolio** (what a dashboard page does):

```python
import pandas as pd
from models.estimation import daily_returns
from models.intake import new_intake, set_values, missing, summary, to_profile
from models.portfolio import build_portfolio
from models.spec import profile_to_spec
from models.universe import load_universe

universe = load_universe()
prices = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
recent = daily_returns(prices).iloc[-504:]          # last two years

intake = new_intake("individual")                  # or "institution"
errors = set_values(intake, {"age": 32, "investable_assets": 120_000})   # [] if all valid
next_question = missing(intake)                     # unanswered variables, most important first
profile = to_profile(intake, universe)              # once nothing required is missing
spec = profile_to_spec(profile)                     # spec.reasons: why each rule was set
result = build_portfolio(recent, universe, spec)    # result.weights, result.explanation
```

| Function | Takes | Returns |
| --- | --- | --- |
| `intake.new_intake(kind)` | `"individual"` or `"institution"` | empty intake (dict) |
| `intake.set_values(intake, updates)` | intake, `{variable: value}` | list of readable errors (valid values are stored) |
| `intake.missing(intake)` | intake | unanswered variables in asking order |
| `intake.summary(intake)` | intake | one line per variable, for the client to confirm |
| `intake.json_schema(kind)` | client type | JSON Schema of all variables (for the chat's tool) |
| `intake.to_profile(intake, universe)` | complete intake, universe | `IndividualProfile` / `InstitutionalProfile` |
| `spec.profile_to_spec(profile)` | profile | `PortfolioSpec` (optimizer inputs + reasons + stats) |
| `portfolio.build_portfolio(returns, universe, spec)` | daily returns, universe, spec | `PortfolioResult`: weights, expected returns, explanation |
| `portfolio.make_client_strategy(universe, spec)` | universe, spec | a strategy for `walk_forward` |
| `backtest.walk_forward(returns, strategy, ...)` | returns, strategy, schedule and trigger options | daily portfolio returns, targets, turnover |
| `evaluate.run_backtests(returns, strategies, ...)` | returns, `{name: strategy}` | `{name: Backtest}` (also the reason for every trade) |
| `macro.scenario_impact(betas, weights, shock)` | fund sensitivities, weights, `fed_scenario(...)` | portfolio and fund effects + explanation |

**For the dashboard:** building one portfolio takes under a second, so do it live (wrap data loading in `st.cache_data`). A full backtest takes a minute or more per client, so charts of past performance should read the saved files in `report/results/` (for example `growth_of_1_dollar.csv`, `crises.csv`, `fed_scenarios.csv`) rather than run backtests on the page.

## Planned: portfolio chat assistant

Not started. The design is still to be decided as a team; it depends on the dashboard being built first.

The idea is a small chat panel in the dashboard, connected to the Claude API, where a client (or we, during the presentation) can ask questions such as "why am I only 40% in stocks?" or "what happens if I retire at 65 instead?".

- **It runs the client survey.** Every variable we collect is defined once in `models/intake.py` (type, allowed values, question, asking order). The chat's only job there is to turn what the client says into values: it calls `set_values(intake, {...})` (which validates them and returns readable errors), asks about the first item from `missing(intake)`, shows `summary(intake)` for the client to confirm, then the model takes over with `to_profile` → `profile_to_spec` → `build_portfolio`. `json_schema()` describes the variables for the chat's tool. Risk answers are recorded as fixed options and scored by our code, never judged by the chat. Later changes ("I got a raise") go through the same `set_values` call. A plain form can use the same functions, so the dashboard works without an API key.
- **It explains; it does not decide.** The portfolio always comes from our models. The assistant is given the client's profile, `PortfolioSpec` (including `spec.reasons`) and the explanation from `build_portfolio`, and answers from those. It should not invent its own allocations or recommend specific trades.
- **What-if questions call our code.** If we let it change inputs (retirement age, risk tolerance, goals), it should re-run `profile_to_spec` and `build_portfolio` through tool use, so every number it quotes comes from the model.
- **API key.** Each person keeps the key in `.streamlit/secrets.toml` (already ignored by git) or the `ANTHROPIC_API_KEY` environment variable. Never commit it. Agree as a team whose key is used and set a spending limit on it.
- **Decided:** the chat asks the risk questions; our code scores them.
- **Open questions:** who builds it; whether it can run what-ifs or only explain; how it is presented in the report (it is a front end to the model, not part of the "AI" that makes decisions).

## Data

- **Funds:** 81 ETFs from a Bloomberg export (`data/ETF data.csv`), turned into `data/universe.csv` by `data/build_universe.py` (asset class, category, ESG score, duplicates). 65 are used after removing duplicates.
- **Prices:** Yahoo Finance through `yfinance`, adjusted for dividends and splits, 2000 to now (`data/load_prices.py`).
- **Macro:** FRED series shared with the Fed project (`data/load_macro.py`).

All data files are committed so nobody has to download them. To add funds or refresh data, see `data/README.md`.
