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

- `app/` Streamlit dashboard. `Home.py` is the entry point; pages are in `app/views/`. See `app/README.md`.
- `models/` Client intake and profiles, policy rules, fund universe, estimation, optimizer, portfolio construction, benchmarks, backtest, evaluation, metrics, and the link to the Fed project. See `models/README.md`.
- `data/` Fund data from Bloomberg, the generated fund list (`universe.csv`), prices (`prices.csv`), U.S. macro data (`macro.csv`), market factors for scenarios and currency (`factors.csv`), each fund's official page (`fund_links.csv`) and the scripts that build them. See `data/README.md`.
- `tests/` Automated checks for the model code (`python3 -m pytest`).
- `report/` Scripts that produce the result tables (`run_backtests.py`, `fed_link.py`), the results in `report/results/`, and figures and text for the written report.
- `.devcontainer/` Settings that set up the Codespace automatically.

## How the manager works

1. **Intake.** The client's answers (age, savings, goals, risk questions, ESG preference, exclusions) are stored as the variables in `models/intake.py`.
2. **Profile and rules.** `models/spec.py` turns them into a `PortfolioSpec`: risk aversion (from the risk questions, lowered if must-have money needed soon couldn't afford a large loss: the limit from how well the goals are funded applies in full to payments due now and fades to nothing for payments 30+ years away, since a distant goal has time to recover and holding fewer stocks would only lower its chance), asset-class limits (equity capped by the time until the money is needed, from 20% to 100%, or by the client's own maximum; bitcoin at most 10%), single-fund cap, ESG minimum score and exclusions. Must-have payments due in the next 3 years, and any money the client might need at short notice, are held in bonds (up to 80%), each counted once. Each rule records a one-sentence reason. Optional personal details (account type, dependents, outside assets, withdrawals in the next 36 months, capacity for loss, dividends) tilt these rules slightly (a tax-sheltered account such as an RRSP, TFSA, 401(k) or IRA leaves out municipal bonds, whose tax exemption it would waste) when given and change nothing when left out (`models/personal.py`); if their limits can't be met alongside the client's other rules, the standard limits are used.
3. **Portfolio.** `models/portfolio.py` estimates risk (Ledoit-Wolf covariance) and expected returns (equilibrium returns: those that make a standard 60/34/5/1 stock/bond/real-asset/crypto portfolio optimal), then solves mean-variance under the client's limits. Duplicate funds are skipped and positions under 2% dropped (re-optimizing until none is left). The result comes with an explanation of which limits shaped it.
4. **Rebalancing.** In the shock-aware setting the manager reviews each portfolio every quarter, and also immediately when it has fallen 10% since the last review (a market shock), and trades back to target if 5% of it has drifted. `models/backtest.py` supports this and plain calendar rebalancing.
5. **Evaluation.** Backtests from 2007 against 60/40, equal weight, minimum variance and Markowitz, plus the 2008, 2020 and 2022 crises (`report/run_backtests.py`).
6. **Link to the Fed project.** Each fund's sensitivity to the policy rate, 10-year yield, inflation and unemployment, and the immediate effect of Fed scenarios on each client; in scenarios a bond fund moves by −duration × the change in the yield at its maturity (published durations in `data/bond_durations.csv`), so look-alike funds move together (`models/macro.py`, `report/fed_link.py`).
7. **Risk and scenarios.** Value at risk and expected shortfall (CVaR), historical and normal (`models/risk_measures.py`); shocks to rates, inflation, oil, stocks, the dollar, credit spreads and bitcoin, and replays of 2008, 2020 and 2022, on a copy of the portfolio (`models/shocks.py`); currency exposure and the minimum-variance hedge ratio for a U.S. investor (`models/fx.py`); the risk-free rate is today's 3-month Treasury bill yield from FRED (`models/rates.py`).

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

## Portfolio assistant (chat)

The **Assistant** page in the dashboard is a chat that runs the client survey and explains the portfolio. It uses the OpenAI API (`app/services/assistant.py`, page `app/views/assistant.py`).

- **It fills in the client's profile, in one go.** The client describes what they're investing for in their own words; the assistant records answers with our `set_values` (validated by `models/intake.py`, the same intake the My Profile page edits). Only the age and the amount are required: anything else left out gets a stated default (`intake.assumed()`), so the portfolio is built as soon as those two are in and the assistant says what it assumed (checked live by `tests/eval_assistant_live.py`).
- **Risk tolerance from any kind of evidence.** A bad-year loss the client could live with, the share they'd want in stocks, a 1-10 self-rating, a hoped-for return, a 50/50 bet. Each converts to risk aversion by a formula (`models/risk.py`); three kinds always settle it, so they are asked together.
- **Any what-if question.** One tool (`models/whatif.py`) changes anything about a copy of the plan (savings, ages, goals added, removed or edited, risk tolerance, ESG, exclusions, a year without savings, a market crash at any age, lower returns, higher inflation), rebuilds the portfolio with the real models, and compares every goal's chance and projected wealth with the current plan. It can also solve for one input ("youngest age I could buy a $250k home", "most I could spend if I retire at 60", "savings needed to retire at 55", "earliest I could retire"): affordable means met in at least 80% of simulated futures. For ages it reports every age range that works, and it rebuilds the plan at the answer until the answer stops changing. Results come with plain-English sentences that the assistant relays.
- **Charts in the chat.** "What happens if interest rates rise 3%?" runs the scenario on a copy of the portfolio and draws it under the reply (the same view as the Scenarios page, with a link to open it there). Downside-risk questions get the VaR chart. Only the chart's settings are kept in the history; the figures are recomputed when drawn.
- **Voice.** The microphone inside the chat box sends speech to OpenAI Whisper (same key). With `ELEVENLABS_API_KEY` in `.env` (optional `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`), turning on "Read replies aloud" speaks each reply with ElevenLabs (`app/services/voice.py`). The browser asks for microphone permission the first time.
- **It explains; it does not decide.** Its tools return the model's portfolio, explanation, goal probabilities, proposed trades and Fed scenarios, and it may only quote numbers from those. It never makes its own allocations or trade recommendations.
- **Setup.** Put `OPENAI_API_KEY=sk-...` in a `.env` file at the repo root (ignored by git), or add it as a Codespaces secret named `OPENAI_API_KEY` (GitHub: your profile → Settings → Codespaces → Secrets, allow this repository, then restart the Codespace), or put `OPENAI_API_KEY = "..."` in `.streamlit/secrets.toml` (ignored by git). Never commit a key. Optional: `OPENAI_MODEL` to pick the model (default `gpt-4.1`; `gpt-4.1-mini` is cheaper but sets up complex what-if questions less reliably). Set a spending limit on the key in your OpenAI account.
- **Terms.** The small "Terms" button under the chat says what is sent where: what the client types or says goes to OpenAI (and replies to ElevenLabs when read aloud). Use made-up details in demos.
- **Saved in the browser.** The profile, the chat and a few preferences are kept in the browser's localStorage (`app/services/persist.py`), so a reload keeps them. Settings → "Reset everything" forgets them.
- **Without a key** the page explains how to add one, and the rest of the dashboard works normally.

## Data

- **Funds:** 82 ETFs listed in `data/funds.csv`, with fund size and costs from Yahoo Finance, built into `data/universe.csv` (asset class, category, duplicates). 61 are used after removing duplicates. Each has a link to its official page in `data/fund_links.csv`. Bloomberg's ESG scores and ratings are private (Bloomberg's terms don't allow redistributing them): they come from `data/private/` or the `BLOOMBERG_FUND_DATA` secret, and public visitors get stated ESG proxies. See `data/README.md`.
- **Prices:** Yahoo Finance through `yfinance`, adjusted for dividends and splits, 2000 to now (`data/load_prices.py`).
- **Macro:** FRED series shared with the Fed project (`data/load_macro.py`).
- **Market factors:** FRED's dollar index, WTI oil, bitcoin and the high-yield spread (`data/load_factors.py`), for scenarios and currency exposure. The risk-free rate is fetched live (FRED DGS3MO) with `macro.csv` as the fallback.

All data files are committed so nobody has to download them. To add funds or refresh data, see `data/README.md`.
