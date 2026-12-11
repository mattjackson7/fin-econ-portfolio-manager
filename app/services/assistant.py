"""The portfolio assistant: a chat that runs the client survey and explains the portfolio.

The chat model never decides anything. It has tools that call our code:
    set_client_info     stores the client's answers through models/intake.py (validated there),
                        so they appear on every page and the portfolio is rebuilt
    get_intake_status   what is answered, what is still needed, the next risk question
    get_portfolio       the manager's portfolio, explanation, goals and proposed trades
    get_fed_scenarios   the effect of Federal Reserve scenarios on this client
    what_if             any hypothetical change to the plan, or solve for the input that makes a goal work
    lookup_funds        facts about any fund, and whether the client holds it
    get_performance     the demo account's performance, vs 60/40, and backtests through past crises
    run_scenario        a shock (rates, inflation, oil, stocks, the dollar, credit, bitcoin) or a past
                        crisis applied to a copy of the portfolio; draws a chart under the reply
    get_scenario_tab    the scenario the client set up on the Scenarios page, with its chart
    get_risk_measures   value at risk and expected shortfall (CVaR), with a chart
    get_fx_exposure     currency exposure and the optimal hedge ratio for a U.S. investor
A tool result may carry an attachment ({"kind": "scenario", ...}): the parameters of a chart, which
run_turn() puts on the final reply and the Assistant page redraws (figures are never stored).
Risk tolerance comes from continuous answers converted by models/risk.py; the assistant chooses how
to ask, our code does the measuring. Every number the assistant quotes must come from a tool result.

run_turn() is independent of Streamlit so it can be tested with a stand-in client.
Uses the OpenAI Chat Completions API with function calling.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from models import whatif
from models.intake import (
    account_check, assumed, json_schema, optional_extras, questions_for_portfolio, summary, worth_asking,
)
from models.portfolio import mix_words, whole_percents
from models.risk_measures import CONFIDENCES, HORIZONS as RISK_HORIZONS
from models.shocks import LABELS as SHOCK_LABELS, POINTS, PRESETS, SHOCK_KEYS
from services import profile
from services import scenarios as scenario_state

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # repo root; ignored by git
DEFAULT_MODEL = "gpt-4.1"  # override with OPENAI_MODEL (in .env, a secret or the environment)
MAX_TOOL_ROUNDS = 8  # stop a turn if the model keeps calling tools
# Sampling: the most likely reply every time, so the same words record the same answers (and so the same
# portfolio). The seed makes OpenAI's remaining randomness repeatable where it supports it.
TEMPERATURE, SEED = 0, 7
API_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")  # all OpenAI accepts in a message
ATTACHMENT = "_attachment"  # a tool result's chart, taken out before the result goes to the model

SYSTEM_PROMPT = """You are the assistant inside Stratos, an AI portfolio manager built by a university team. Talk with
the client the way a knowledgeable, friendly financial adviser would in a normal conversation: follow their
lead, understand what they mean rather than the literal words, answer the question they actually asked, and
keep the conversation natural. You can discuss anything about investing, saving, retirement planning and how
Stratos works, and chat briefly about anything else before steering back.

Your priorities, in order:
1. Answer what the client is asking right now: their portfolio, a what-if, a fund, their performance, how
   Stratos works, or a general finance question.
2. Keep their profile up to date: record anything they mention that fits a variable, whenever it comes up.
3. When it fits naturally (not in the middle of answering something else), fill in whatever the model still
   needs to build their portfolio.

HOW STRATOS WORKS (explain it this way when asked):
- The client's answers (age, savings, goals, risk evidence, ESG preference, exclusions, plus any optional personal
  details) become a policy: their
  horizon is the value-weighted time until goals are paid; equity is capped from 20% at a 0-year horizon to 100%
  at 30+ years, unless the client sets their own equity_limit (any level up to 100%, whatever the horizon); risk
  tolerance is lowered if must-have money needed soon couldn't afford a big loss (risk capacity: from how well the
  must-have goals are funded, applied in full to payments due now and fading to nothing for payments 30+ years
  away, since a distant goal has time to recover and holding fewer stocks would only lower its chance); ESG and
  exclusions become limits. Must-have payments due in the next 3 years are held in bonds (up to 80%).
- Optional personal details tailor it slightly, and the portfolio is built exactly the same without them: the
  account type checks the contribution limit (RRSP, TFSA, 401(k), Roth/traditional IRA; plus a note on U.S.
  withholding tax for TFSAs); dependents lower the risk they can afford, and any yearly cost for them paid from
  the account becomes a goal; a home or other assets add to what could make up a loss, and gold, property, crypto
  or a business held outside shrink those asset classes inside the account; money they'll withdraw in the next
  36 months is held in bonds and counted ONCE (the 36-month total includes goals already due then; only the rest
  is added as a goal); money they might need at short notice (emergency_fund) is a reserve held in bonds, never
  counted as spending; a low or medium capacity for loss caps the risk used (risk used = the lower of
  willingness and capacity); dividends paid out instead of reinvested lower projected growth, not the mix; in a
  tax-sheltered account (RRSP, TFSA, 401(k), IRA) municipal bonds are left out, since their tax exemption would be
  wasted. Taxes are not otherwise modelled: never give taxes as the reason for a choice unless a tool result does.
- Expected returns are equilibrium returns: the returns that would make a standard 60/34/5/1
  stock/bond/real-asset/crypto portfolio optimal, so the model never chases recent winners. Risk is estimated
  from the last two years of daily returns with Ledoit-Wolf shrinkage. Mean-variance optimization then picks the
  mix within the limits, from 61 US-listed ETFs (near-identical duplicates removed, e.g. JNK for HYG, VTEB for MUB,
  IAGG for BNDX); positions under 2% are dropped. Bitcoin (IBIT) is its own "crypto" asset class, capped at 10%, and can be excluded like any category.
- The risk-free rate is today's 3-month Treasury bill yield from FRED, checked daily; the client can set their own
  on Optimize. It sets the capital market line and Sharpe ratios, not which funds are chosen.
- The portfolio is reviewed every quarter, immediately after a 10% fall, and rebalanced if 5% drifts from
  target. Backtests since 2007 compare clients with 60/40, equal weight, minimum variance and Markowitz.
- Goal chances come from simulating 2,000 possible futures of the target portfolio, with the client's yearly
  savings added, in today's dollars (inflation 2%): a "$400,000" goal means $400,000 of today's buying power. Every
  page and tool uses the same portfolio and the same futures, so the same goal has the same chance everywhere.
- The Fed link estimates each fund's sensitivity to interest rates, inflation and unemployment; in scenarios a
  bond fund moves by -duration x the change in the yield at its maturity, so look-alike funds move together.

TOOLS AND NUMBERS:
- Numbers about this client (their portfolio, chances, projections, performance, what-ifs) must come from a
  tool result. Never estimate them yourself, and never recommend trades or allocations of your own.
- General finance knowledge (what an ETF or a bond is, how diversification or compounding works, the pros
  and cons of paying down debt vs investing, what the Fed does) you may explain from your own knowledge.
  If you mention a general market figure, say it is a rough historical rule of thumb, not a forecast.
- get_intake_status: what's recorded and what's still needed. Call it at the start of a conversation and
  before saying anything is missing (the client may have filled things in on the My Profile page).
- set_client_info: record values. get_portfolio: their portfolio, explanation, goal chances, trades.
- PRESENTING THE PORTFOLIO: open with one or two sentences: target_mix_in_words word for word (e.g. "87% stocks,
  2% bonds, 11% real assets across 17 funds") and the single biggest reason, taken from why (usually the risk_used
  step and what decided it). Then, briefly, two or three more steps from why in plain words. Every percentage
  comes from target_mix_in_words, target_mix_percent or target_holdings_percent exactly as given (they add up to
  100); never round, estimate or restate one yourself, never give two different figures for the same thing, and
  never say the mix matches a preference it doesn't: if they asked for about 20% in stocks and the mix has 21%,
  say 21% and, if it differs, why (their answers are averaged). account_holdings_today are the demo account's
  positions today, which drift from the target between reviews; don't present them as the portfolio.
  End by mentioning that the Portfolio page shows every step (a button to it appears under your reply).
- GOALS: goals in get_portfolio are in today's dollars, with the chance each is met. Say so when you give an
  amount or a chance ("$400,000 in today's dollars, about $594,000 in 2046 dollars: a 90% chance"). Never say
  that less risk raises the chance of reaching a goal many years away: for a distant goal more growth helps, and
  saving more, a later date or a smaller goal is what raises a low chance.
- WHEN AN ANSWER CHANGED THE PORTFOLIO (what_changed is present): lead with mix_before_in_words and
  mix_now_in_words, then name each step that moved and why, e.g. "the $10,000 a year for your kids starts next
  year, so the next three years of it, $30,000, is now held in bonds; it is also a must-have goal, so your goals
  are 71% funded instead of 88%". Only name steps listed in what_changed, with their before and after values.
- what_if: any hypothetical or "how much / what age" question (see below). lookup_funds: facts about any
  fund (what it is, its category, cost, ESG score, whether the client holds it, why a fund isn't used).
- get_performance: how their (demo) account has done, vs 60/40 (returns and statistics for both), and
  backtests through past crises.
- "Why do I hold X?": combine lookup_funds with get_portfolio's explanation. The model starts from a
  reference portfolio that holds each fund roughly in proportion to its size (reference_portfolio_share), so
  big funds get bigger expected returns; the optimizer then adjusts for the client's risk and limits.
- Only make comparisons the tool results support (e.g. don't say their portfolio is less volatile than
  60/40 unless both volatilities are in the result).
- get_fed_scenarios: a quick table of standard Federal Reserve scenarios.
- run_scenario: ANY "what happens if rates / inflation / oil / stocks / the dollar / credit spreads / bitcoin ...",
  or "how would I do in a 2008-style crash" question. Use a preset when one matches exactly, otherwise a custom
  shock (rates, yields, inflation, unemployment and spreads in percentage points; prices as fractions, -0.3 =
  -30%). A chart of the portfolio through the shock appears under your reply: say "the chart below" and quote
  only the tool's numbers. It runs on a copy; the real portfolio never changes.
- get_scenario_tab: when they ask about "my scenario" or what they set up on the Scenarios page.
- get_risk_measures: value at risk, expected shortfall / CVaR, "how much could I lose in a bad day/month".
  CVaR and expected shortfall are the same thing. A chart appears below your reply.
- get_fx_exposure: currency risk, the dollar, hedging, "should I hedge my international funds".

FILLING IN THE PROFILE:
- Record every value you can as soon as you can, including implied ones and simple arithmetic: "I'm 29 and
  want to retire in 30 years" means retiring at 59; "I save 20% of my $90k salary" is annual_savings 18000;
  "I'll stop saving when I retire" sets savings_until_age to the retirement age. Record "no" answers too
  (no ESG preference = esg_preference "none", nothing to avoid = excluded_categories [], no savings = 0).
- Translate indirect statements into the closest variable instead of insisting on exact wording; if you
  inferred or rounded something, record it and confirm it in plain words.
- ASK FOR EVERYTHING AT ONCE. get_intake_status and set_client_info return ask_all_of_these: every item still
  needed before a portfolio can be built. Whenever it is not empty, ask for ALL of it in ONE message: a short
  numbered checklist (one line each, in your own words, with a quick example answer), and tell them they can
  answer in one go, in any order, in their own words. If set_client_info returned errors, put what needs fixing
  in that same checklist. Never ask one item at a time and never say "one more thing" unless ask_all_of_these
  has exactly one item. This is the one place a list is right.
- OPTIONAL EXTRAS, offered once. optional_extras_not_given lists optional personal details (account type,
  dependents, other assets, withdrawals in the next 36 months, capacity for loss, dividends). In the SAME message
  as the checklist, add one last line saying they can also mention any of these to tailor the plan, all
  skippable. Never ask about them in a separate message, never wait for them, and never ask again once offered:
  the portfolio is built without them. Record them whenever the client mentions them, even later.
- Prefer a sensible assumption over a follow-up question for details that change little: e.g. a monthly
  retirement income with no end age gets end_age 90, savings with no stop age stop at the retirement goal's start.
  Record the assumption and state it in one short line so they can correct it.
- Don't ask about other optional items (ESG, exclusions, emergency fund, a cap on stocks): apply the defaults in
  assumed_defaults and mention them in one short line ("I've assumed no ESG preference and nothing to avoid;
  tell me if that's wrong").
- Personal details in passing: "it's in my TFSA" = account_type "tfsa"; "I earn 85k" = annual_income 85000;
  "two kids" = dependents 2; "I spend 12k a year on the kids from this account until they finish school in 8
  years" = dependent_support 12000, dependent_support_years 8 (don't also add it as a goal, and don't set
  dependent_support for costs already listed as a goal); "my house is worth 600k with 200k left on the mortgage"
  = outside_assets {"home_equity": 400000}; "I'll need 30k from this over the next couple of years" =
  short_term_withdrawals true, short_term_amount 30000; "I'd rather take the dividends" = reinvest_dividends
  false; "losing money would really hurt, my job isn't secure" = risk_capacity "low".
- Contribution limits: when account_check is present, tell the client its message in one sentence (and a note
  only if it matters to them). Never compute limits yourself.
- As soon as portfolio_ready is true, call get_portfolio in the same turn and present the portfolio: don't
  wait to be asked.
- Goals: amounts are per payment ($4,500 a month = amount 4500, per_year 12) and monthly payments need an
  end age; if the client gives no amount or end age, suggest one in the checklist. Check goals_in_words.
- Risk tolerance comes from evidence of any kind (risk_status.any_of_these_kinds_counts): "hoping for 8% a
  year" = target_return 0.08; "about 70% in stocks" = stock_share 0.7; "a 20% drop would stress me" = max_loss
  0.2; "I'm maybe a 7" = self_rating 7; "losing $30k is my limit" = max_loss_dollars 30000; "I'd take the sure
  thing every time" = bet_preference "always_sure" ("usually" = usually_sure; "I'd take the gamble" = usually_bet).
  certainty_equivalent is ONLY the smallest sure gain at which they'd be torn: "I'd take a sure 2% over that bet"
  is a preference, so record bet_preference, never certainty_equivalent 0.02 (that would read them as aggressive).
  A share in stocks they'd like is stock_share, one piece of evidence averaged with the others, not a limit: set
  equity_limit only when they call it a maximum ("never more than 50% in stocks"), and don't call stock_share a
  cap. Record what they expressed, never your own guess of their tolerance.
- Money needed soon: if they mention both money they might need at short notice and withdrawals over the next 36
  months (or a goal due then), ask in the same message whether it is the same money; if it is, record it once (as
  short_term_amount or the goal), and use emergency_fund only for a reserve on top of planned spending.

WHAT-IFS (the what_if tool): put the hypothetical in `changes` (savings, ages, goals added/removed/edited,
risk tolerance, ESG, exclusions, pause_savings, market_shocks, lower returns, inflation) and use `solve_for`
when they ask for a number. "Affordable" means met in at least 80% of simulated futures. Base your reply on
the `answer` and `comparison` sentences in the result and don't reinterpret them (a "smallest yearly savings
that works" is the minimum they could save). Nothing in a what-if is saved unless they ask you to record it.
Use the client's actual goal names:
- "Would I be OK if ...?" / "What happens if ...?": only changes; answer from the comparison.
- "Save how much to retire at 55 on the same income?": changes = {"savings_until_age": 55, "update_goals":
  {"<income goal>": {"start_age": 55}}}, solve_for = {"variable": "annual_savings", "target": "<income goal>"}.
- "Earliest I could retire?": solve_for = {"variable": "retirement_age", "goal": "<income goal>", "target": "<income goal>"}.
- "Most I could spend monthly retiring at 60?": changes = {"savings_until_age": 60, "update_goals":
  {"<income goal>": {"start_age": 60}}}, solve_for = {"variable": "goal_amount", "goal": "<income goal>", "target": "<income goal>"}.
- "Youngest I could buy a $250k home?": changes = {"add_goals": [{"name": "Home", "amount": 250000,
  "start_age": <any age>}]}, solve_for = {"variable": "goal_start_age", "goal": "Home", "target": "all_essential"}.
- "A year off at 35 and a 30% crash the year after": changes = {"pause_savings": [{"from_age": 35, "to_age": 35}],
  "market_shocks": [{"age": 36, "return": -0.30}]}. A smaller age is earlier.

STYLE: warm, plain English, short paragraphs; match the client's tone. Answer first, then add one useful
next step or question if it helps. Replies may be read aloud, so avoid tables and long lists (except the
one-message checklist of missing details). Model figures
are estimates and backtests, not guarantees: say so briefly with projections. This is a student project,
not financial advice: mention it if they ask for personal advice beyond what the model provides."""


# ---- Tools ----
def _what_if_schema() -> dict:
    """The what_if tool's parameters: changes (any intake variable, goal edits, assumptions) and solve_for."""
    variables = {k: v for k, v in json_schema("individual")["properties"].items()}
    goal = variables["goals"]["items"]
    changes = {
        "type": "object", "additionalProperties": False,
        "description": "What to change in a copy of the plan. Leave out anything that stays the same.",
        "properties": {
            **{k: v for k, v in variables.items() if k != "goals"},
            "add_goals": {"type": "array", "items": goal, "description": "Goals to add."},
            "remove_goals": {"type": "array", "items": {"type": "string"}, "description": "Names of goals to drop."},
            "update_goals": {"type": "object", "description": "{goal name: {field: new value}}, e.g. "
                             "{\"Retirement income\": {\"amount\": 6000, \"start_age\": 60}}.",
                             "additionalProperties": {"type": "object"}},
            "risk_tolerance": {"type": "number", "minimum": 1, "maximum": 10,
                               "description": "Use this 1-10 risk tolerance instead of the measured one."},
            "expected_return": {"type": "number", "description": "Assume this real yearly return (e.g. 0.03)."},
            "volatility": {"type": "number", "description": "Assume this yearly volatility (e.g. 0.20)."},
            "inflation": {"type": "number", "description": "Assume this inflation rate (default 0.02)."},
            "first_year_return": {"type": "number", "description": "A crash or boom right away, e.g. -0.30."},
            "pause_savings": {"type": "array", "description": "Ages with no savings, e.g. a year off work at 35: "
                              "[{\"from_age\": 35, \"to_age\": 35}].", "items": {"type": "object", "properties": {
                                  "from_age": {"type": "number"}, "to_age": {"type": "number"}}, "required": ["from_age"]}},
            "market_shocks": {"type": "array", "description": "Market crashes or booms at given ages, e.g. a 30% "
                              "fall at 36: [{\"age\": 36, \"return\": -0.30}].", "items": {"type": "object", "properties": {
                                  "age": {"type": "number"}, "return": {"type": "number"}}, "required": ["age", "return"]}},
        },
    }
    solve = {
        "type": "object", "additionalProperties": False, "required": ["variable"],
        "description": "Find the value of one input that makes the target succeed often enough.",
        "properties": {
            "variable": {"type": "string", "enum": list(whatif.SOLVE_VARIABLES)},
            "goal": {"type": "string", "description": "The goal whose amount or ages are solved for (goal_* and retirement_age)."},
            "target": {"type": "string", "description": "Goal name whose probability must be met, or 'all_essential' (default)."},
            "probability": {"type": "number", "description": "Required share of futures (default 0.8)."},
            "want": {"type": "string", "enum": ["smallest", "largest"], "description": "Which working value "
                     "to report: smallest (youngest age, least savings; default) or largest (most income, "
                     "latest age). For ages, works_for lists every age range that works."},
            "low": {"type": "number", "description": "Optional lower end of the search."},
            "high": {"type": "number", "description": "Optional upper end of the search."},
        },
    }
    return {"type": "object", "additionalProperties": False, "properties": {"changes": changes, "solve_for": solve}}


def tool_definitions() -> list[dict]:
    """Returns the tool list in the Chat Completions format."""
    return [
        {"type": "function", "function": {
            "name": "set_client_info",
            "description": "Record any of the client's answers. Pass only the variables you have values for. "
                           "Returns errors (if any) and what is still needed.",
            "parameters": {"type": "object", "properties": {"updates": json_schema("individual")},
                           "required": ["updates"], "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "get_intake_status",
            "description": "What the client has answered, what is still needed (most important first), "
                           "and where the risk tolerance estimate stands (risk_status).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "get_portfolio",
            "description": "The manager's recommended portfolio for this client: holdings, expected return "
                           "and volatility, the explanation of every rule applied, each goal's probability, "
                           "and the trades proposed. Only works once the information is complete.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "what_if",
            "description": "Answer ANY what-if question about the client's plan. Apply `changes` to a copy of the "
                           "plan (nothing is saved) and get the rebuilt portfolio, each goal's probability and "
                           "projected wealth next to the current plan; and/or `solve_for` the value of one input "
                           "that makes a goal (or all must-have goals) succeed in at least 80% of simulated futures. "
                           "Examples: youngest age for a purchase = add the goal in changes, then solve_for "
                           "goal_start_age; most income at retirement = solve_for goal_amount on the income goal; "
                           "earliest retirement = solve_for retirement_age; savings needed = solve_for annual_savings; "
                           "a market crash = changes.first_year_return -0.3. Needs a complete profile.",
            "parameters": _what_if_schema(),
        }},
        {"type": "function", "function": {
            "name": "lookup_funds",
            "description": "Facts about funds: name, asset class, category, expense ratio (%), ESG score, fund "
                           "size, whether the optimizer uses it (or which fund it duplicates), and the client's "
                           "current weight. Give tickers, or a category such as 'emerging_equity' or 'bonds'.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "tickers": {"type": "array", "items": {"type": "string"}},
                "category": {"type": "string"}}},
        }},
        {"type": "function", "function": {
            "name": "get_performance",
            "description": "How the client's demo account has done (by period, vs 60/40, realized statistics) "
                           "and backtest results since 2007 and through the 2008, 2020 and 2022 crises for the "
                           "example clients and benchmarks.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "run_scenario",
            "description": "Apply a shock to a COPY of the client's portfolio (nothing changes) and draw a chart of "
                           "it under your reply: the immediate effect in % and $, what drove it, the value over "
                           "the next ten years with and without the shock, and goal chances before and after. "
                           "Give a preset, or a custom shock (any mix of factors). Needs a complete profile.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "preset": {"type": "string", "enum": list(PRESETS),
                           "description": "; ".join(f"{k}: {p.label}" for k, p in PRESETS.items())},
                "shock": {"type": "object", "additionalProperties": False, "description": "A custom shock, used "
                          "when no preset is given. Leave out factors that don't move.",
                          "properties": {k: {"type": "number", "description": SHOCK_LABELS.get(k, k) + (
                              ": change in percentage points, e.g. 3 for +3 points" if k in POINTS
                              else ": change as a fraction, e.g. -0.3 for -30%")} for k in SHOCK_KEYS}},
                "portfolio": {"type": "string", "enum": ["optimized", "current"],
                              "description": "Which portfolio to test. Default optimized: the portfolio get_portfolio "
                                             "presents and every goal chance is planned on. current = the demo "
                                             "account's drifted holdings, only if the client asks about those."},
                "co_move": {"type": "boolean", "description": "Let market factors not given move as they typically "
                            "do alongside the given ones (default true)."}}},
        }},
        {"type": "function", "function": {
            "name": "get_scenario_tab",
            "description": "The scenario the client set up on the Scenarios page, its results, and its chart.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "get_risk_measures",
            "description": "Value at risk (VaR) and expected shortfall (CVaR, the same thing) of the current and "
                           "optimized portfolios, in % and $: historical (today's weights on 5 years of real daily "
                           "returns) and normal-distribution estimates. Draws a chart of the returns under your reply.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "confidence": {"type": "number", "enum": list(CONFIDENCES), "description": "Default 0.95."},
                "horizon": {"type": "string", "enum": list(RISK_HORIZONS), "description": "Default 1 day."}}},
        }},
        {"type": "function", "function": {
            "name": "get_fx_exposure",
            "description": "For a U.S. (dollar) investor: how much of the portfolio is in foreign markets, how much "
                           "it moves with foreign currencies, the minimum-variance hedge ratio (split into hedging "
                           "the currency held and the safe-haven part), and volatility with and without hedging.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "portfolio": {"type": "string", "enum": ["optimized", "current"],
                              "description": "Default optimized (the recommended portfolio)."}}},
        }},
        {"type": "function", "function": {
            "name": "get_fed_scenarios",
            "description": "The estimated immediate effect on this client's portfolio of Federal Reserve "
                           "scenarios (rate hikes and cuts, QE, an inflation surprise).",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        }},
    ]


def _goal_words(g: dict) -> str:
    """Takes a stored goal; returns it in words, e.g. "Retirement income: $4,500 a month from 65 to 90"."""
    if g["per_year"] == 12:
        when = f"a month from age {g['start_age']:g} to {g['end_age']:g}" if g["end_age"] else f"a month from age {g['start_age']:g}"
    elif g["end_age"]:
        when = f"a year from age {g['start_age']:g} to {g['end_age']:g}"
    else:
        when = f"once, at age {g['start_age']:g}"
    return f"{g['name']}: ${g['amount']:,.0f} {when}" + ("" if g["essential"] else " (nice-to-have)")


DEFAULTS_IN_WORDS = {"esg_preference": "no ESG preference", "excluded_categories": "nothing to avoid",
                     "emergency_fund": "no emergency fund set aside", "annual_savings": "no further savings",
                     "equity_limit": "the share in stocks set by your horizon",
                     "reinvest_dividends": "dividends reinvested"}


def _status(errors: list | None = None) -> dict:
    """What is recorded, what is still needed (all of it, to ask at once), the optional extras not yet
    given, the account's contribution check, and one instruction for the next message."""
    intake = profile.intake()
    ask = questions_for_portfolio(intake)
    # While the age or amount is missing, the same one message also asks for goals, savings and risk: they
    # shape the plan most. Only the first two can hold the portfolio up.
    ask = ask + [f for f in worth_asking(intake) if f not in ask] if ask else ask
    ready = not profile.missing_required()
    extras = optional_extras(intake)
    out = {
        "answered": summary(intake),
        "portfolio_ready": ready,
        "ask_all_of_these": [{"variable": f.name, "question": f.question} for f in ask],
        "optional_extras_not_given": [{"variable": k, "ask": v} for k, v in extras.items()],
        "assumed_defaults": assumed(intake) + [DEFAULTS_IN_WORDS[k] for k in DEFAULTS_IN_WORDS if intake.get(k) is None],
    }
    check = account_check(intake)
    if check:
        out["account_check"] = check
    fix = " and what needs fixing from errors" if errors else ""
    if ask:
        out["instruction"] = (
            (f"Ask for every item in ask_all_of_these{fix} in ONE message, as a short numbered checklist. Say rough "
             "answers are fine and anything they skip gets a sensible default; only the age and the amount are "
             "needed to build it." if len(ask) > 1 or errors else "Ask for this last item.")
            + (" In that same message, if you haven't already, add one line offering optional_extras_not_given "
               "(all optional, skip any). Never ask about them separately." if extras else ""))
    elif errors:
        out["instruction"] = ("Some values were rejected: ask to fix them in ONE message. Optional details never "
                              "hold up the portfolio.")
    elif ready:
        out["instruction"] = ("Enough to build the portfolio: call get_portfolio now and present it. In one short "
                              "line, say what you assumed for anything they didn't mention (the first items of "
                              "assumed_defaults: risk level, goals, savings) so they can correct it. Don't ask for "
                              "more before presenting; details never hold up the portfolio.")
    out["risk_status"] = profile.risk_status()
    return out


def _portfolio(source) -> dict:
    if profile.missing_required():
        return {"error": "Information incomplete", "still_needed": profile.missing_required()}
    problem = source.problem() if hasattr(source, "problem") else None
    if problem:
        return {"error": problem}
    a = source.assessment()
    opt = source.optimization(profile.intake())
    trail = source.decision_trail() if hasattr(source, "decision_trail") else None
    why = {}
    if trail is not None:
        why = {
            "target_mix_in_words": _mix_in_words(trail.mix),
            "target_mix_percent": whole_percents({s.label: s.weight for s in trail.mix}),
            "target_holdings_percent": whole_percents({t: w for t, _, w in trail.top}),
            "why": [{"step": s.step, "result": s.value, "because": s.detail} for s in trail.steps],
            "recorded_but_not_changing_the_mix": list(trail.unused),
        }
        if trail.changes:
            why["what_changed"] = {
                "mix_before_in_words": _mix_in_words(trail.mix_before or ()),
                "mix_now_in_words": _mix_in_words(trail.mix),
                "steps": [{"step": c.step, "before": c.before, "after": c.after, "because": c.detail}
                          for c in trail.changes]}
        why[ATTACHMENT] = {"kind": "portfolio"}
    return {
        **why,
        "summary": a.headline if a else None,
        "explanation": list(opt.explanation) if opt else [],
        "expected_return": opt.optimized.expected_return if opt else None,
        "volatility": opt.optimized.volatility if opt else None,
        "account_holdings_today": [{"ticker": h.ticker, "name": h.name, "weight": round(h.weight, 4), "value": round(h.value or 0),
                      "return_since_purchase": round(h.realized_return or 0, 4)} for h in source.holdings()],
        "goals": [_goal(g) for g in source.goal_outlook(profile.intake())],
        "proposed_trades": [{"ticker": t.ticker, "from": round(t.current_weight, 4), "to": round(t.target_weight, 4),
                             "reason": t.reason} for t in source.proposed_trades()],
        "account_check": account_check(profile.intake()),
        "optional_extras_not_given": list(optional_extras(profile.intake())),
        "notes": ["Figures are model estimates and backtests (values in dollars, returns as fractions).",
                  "target_mix_in_words, target_mix_percent and target_holdings_percent are the portfolio the model chose, in whole percents that add up to 100: quote them as given, never re-round. account_holdings_today have drifted from it since the last review.",
                  "Goal chances are for the target portfolio over 2,000 simulated futures with yearly savings included, the same figures the My Profile and Scenarios pages show. Amounts are in today's dollars (after 2% yearly inflation): say so, e.g. \"$400,000 in today's dollars (about $594,000 then)\".",
                  "The account is a demo: the client's amount invested in Jan 2024 and run by the manager since (a real backtest), so account_holdings_today values include that growth. Plans and goals use the amount they have today."],
    }


def _mix_in_words(slices) -> str:
    """Takes asset-class slices; returns "30% stocks, 70% bonds" in whole percents that add up to 100."""
    return mix_words({s.label: s.weight for s in slices}, sep=", ")


def _goal(g) -> dict:
    """Takes a GoalOutlook; returns it for the assistant: amounts in today's dollars and in the dollars of the year
    paid, when, and the chance it is met."""
    out = {"name": g.name, "chance_met": round(g.probability, 3)}
    if g.amount is not None:
        per = {1: " a year", 12: " a month", 4: " a quarter"}.get(g.payments_per_year, f" {g.payments_per_year} times a year")
        regular = g.end_age is not None and g.end_age > g.start_age
        out["amount_in_todays_dollars"] = round(g.amount)
        out["paid"] = (f"{per.strip()} from age {g.start_age:.0f} to {g.end_age:.0f}" if regular
                       else f"once, at age {g.start_age:.0f}")
        if g.amount_then is not None and g.year_paid is not None:
            out["first_payment_in_dollars_of_" + str(g.year_paid)] = round(g.amount_then)
        out["must_have"] = g.essential
    return out


def _fed(source) -> dict:
    table = source.rate_sensitivity()
    if table is None:
        return {"error": "Information incomplete", "still_needed": profile.missing_required()}
    return {"immediate_portfolio_impact": {k: round(float(v), 4) for k, v in table["Portfolio impact"].items()},
            "note": "Immediate one-off effect of each change, from each fund's estimated sensitivity; not a forecast."}


def _what_if(a: dict, source) -> dict:
    if source is None or not hasattr(source, "whatif_context"):
        return {"error": "What-if analysis is not available without the models connected."}
    universe, window, risk_free = source.whatif_context()
    return whatif.run(profile.intake(), universe, window, risk_free, changes=a.get("changes") or {},
                      solve_for=a.get("solve_for"))


def _incomplete() -> dict:
    return {"error": "Information incomplete", "ask_all_of_these": [f.name for f in questions_for_portfolio(profile.intake())]}


def _scenario(state: dict, source) -> dict:
    """Runs a scenario state (services/scenarios.py) and returns its figures and a chart attachment."""
    state = scenario_state.clean(state)
    if not hasattr(source, "scenario"):
        return {"error": "Scenarios are not available without the models connected."}
    o = source.scenario(state["preset"], state["shock"], state["co_move"], state["portfolio"])
    if o is None:
        return _incomplete()
    return {
        "scenario": o.name, "description": o.description, "portfolio": o.portfolio,
        "immediate_return": round(o.impact, 4), "value_before": round(o.value_before),
        "value_change": round(o.value_before * o.impact), "value_after": round(o.value_before * (1 + o.impact)),
        "what_moved": [{"factor": f.label, "move": f.move, "effect_on_portfolio": round(f.contribution, 4),
                        "typical_co_move": f.implied} for f in o.factors],
        "largest_fund_effects": [{"ticker": f.ticker, "weight": round(f.weight, 3), "fund_return": round(f.fund_return, 4),
                                  "effect_on_portfolio": round(f.contribution, 4)}
                                 for f in sorted(o.funds, key=lambda f: f.contribution)[:5]],
        "median_value_in_10_years": {"without_shock": round(o.base.median[-1]), "with_shock": round(o.shocked.median[-1])},
        "goal_chances": {g.name: {"before": round(g.before, 3), "after": round(g.after, 3)} for g in o.goals},
        "explanation": list(o.explanation),
        "note": "Run on a copy of the portfolio; nothing was changed. A chart of this appears below your reply. "
                "Goal chances are in today's dollars; on the optimized portfolio, 'before' equals get_portfolio's.",
        ATTACHMENT: {"kind": "scenario", **state},
    }


def _risk(arguments: dict, source) -> dict:
    conf = arguments.get("confidence") or CONFIDENCES[0]
    conf = min(CONFIDENCES, key=lambda c: abs(c - float(conf)))
    horizon = arguments.get("horizon") if arguments.get("horizon") in RISK_HORIZONS else "1 day"
    r = source.risk_measures(conf, RISK_HORIZONS[horizon]) if hasattr(source, "risk_measures") else None
    if r is None:
        return _incomplete()

    def tail(t):
        return {"var": round(t.var, 4), "var_dollars": round(t.var * r.value), "expected_shortfall": round(t.es, 4),
                "expected_shortfall_dollars": round(t.es * r.value),
                "normal_estimate": {"var": round(t.var_parametric, 4), "expected_shortfall": round(t.es_parametric, 4)}}

    return {"confidence": conf, "horizon": horizon, "account_value": round(r.value),
            "current": tail(r.current), "optimized": tail(r.optimized),
            "history": f"Today's weights applied to real daily returns, {r.start} to {r.end} ({r.days} days).",
            "meaning": f"VaR: on {1 - conf:.0%} of {horizon.replace('1 ', '')}s, a loss at least this large. Expected "
                       "shortfall (CVaR): the average loss on those days. Losses are positive numbers.",
            ATTACHMENT: {"kind": "risk", "confidence": conf, "horizon": horizon}}


def _fx(arguments: dict, source) -> dict:
    which = "current" if arguments.get("portfolio") == "current" else "optimized"
    e = source.fx_exposure(which) if hasattr(source, "fx_exposure") else None
    if e is None:
        return _incomplete()
    return {"portfolio": which, "foreign_share": round(e.foreign_share, 3), "currency_exposure": round(e.currency_exposure, 3),
            "min_variance_hedge_ratio": round(e.hedge_ratio, 3), "of_which_currency_held": round(e.currency_exposure, 3),
            "of_which_safe_haven": round(e.safe_haven_part, 3), "volatility_unhedged": round(e.volatility, 4),
            "volatility_hedging_currency_held": round(e.volatility_currency_hedged, 4),
            "volatility_at_min_variance_hedge": round(e.volatility_min_variance, 4),
            "by_fund": [{"ticker": t, "weight": round(w, 3), "currency_exposure": round(x, 2)} for t, w, x in e.by_fund
                        if abs(x) >= 0.05],
            "explanation": list(e.explanation),
            "note": "For information: the portfolio holds no currency hedges. Hedging costs or earns roughly the gap "
                    "between U.S. and foreign short-term rates (not modelled)."}


def call_tool(name: str, arguments: dict, source) -> dict:
    """Takes a tool name, its arguments and the data source; runs it and returns a JSON-able result."""
    if name == "set_client_info":
        updates = arguments.get("updates", {})
        errors = profile.update(updates)
        out = {"stored": [k for k in updates if not any(e.startswith(f"{k}:") for e in errors)],
               "errors": errors, **_status(errors)}
        goals = profile.goals()
        if "goals" in updates and goals:  # in words, so a wrong amount or frequency is easy to spot
            out["goals_in_words"] = [_goal_words(g) for g in goals]
        return out
    if name == "get_intake_status":
        return _status()
    if name == "get_portfolio":
        return _portfolio(source)
    if name == "get_fed_scenarios":
        return _fed(source)
    if name == "run_scenario":
        preset = arguments.get("preset")
        state = {"preset": preset if preset in PRESETS else None, "shock": arguments.get("shock") or {},
                 "co_move": arguments.get("co_move", True), "portfolio": arguments.get("portfolio", "optimized")}
        if state["preset"] is None and not scenario_state.clean(state)["shock"]:
            return {"error": "Give a preset or a shock with at least one factor that moves."}
        return _scenario(state, source)
    if name == "get_scenario_tab":
        out = _scenario(scenario_state.get(), source)
        out["set_on_scenarios_page"] = scenario_state.label(scenario_state.get())
        return out
    if name == "get_risk_measures":
        return _risk(arguments, source)
    if name == "get_fx_exposure":
        return _fx(arguments, source)
    if name == "what_if":
        return _what_if(arguments, source)
    if name == "lookup_funds":
        if source is None or not hasattr(source, "fund_info"):
            return {"error": "Fund data is not available."}
        funds = source.fund_info(arguments.get("tickers"), arguments.get("category"))
        return {"funds": funds} if funds else {"error": "No matching funds in the Stratos universe."}
    if name == "get_performance":
        report = source.performance_report() if source is not None and hasattr(source, "performance_report") else None
        return report or {"error": "Information incomplete", "still_needed": profile.missing_required()}
    return {"error": f"Unknown tool {name}"}


# ---- The conversation ----
def complete_history(messages: list[dict]) -> list[dict]:
    """Takes the conversation; returns it without unfinished tool calls: an assistant message whose tool
    calls didn't all get a result (a turn cut off midway, e.g. by a page rerun), and any tool result with
    no call before it. OpenAI rejects a conversation containing either, which would fail every later turn."""
    out, i = [], 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "tool":  # a result whose call was dropped
            i += 1
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                j += 1
            answered = {r.get("tool_call_id") for r in messages[i + 1:j]}
            if {c["id"] for c in m["tool_calls"]} <= answered:
                out.extend(messages[i:j])
            i = j
            continue
        out.append(m)
        i += 1
    return out


def for_api(messages: list[dict]) -> list[dict]:
    """The conversation as OpenAI accepts it: only complete tool calls (complete_history), and only the
    keys OpenAI knows (chart attachments stay here)."""
    return [{k: v for k, v in m.items() if k in API_KEYS} for m in complete_history(messages)]


def run_turn(client, model: str, messages: list[dict], source) -> str:
    """Takes an OpenAI client (or a stand-in), the model name, the conversation so far (which is
    extended in place with the model's tool calls and results) and the data source; runs tools
    until the model answers in text, and returns that text. Charts the tools asked for are put on
    the final reply as "attachments"."""
    attachments = []

    def finish(text: str) -> str:
        reply = {"role": "assistant", "content": text}
        if attachments:
            reply["attachments"] = attachments
        messages.append(reply)
        return text

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=model, messages=[{"role": "system", "content": SYSTEM_PROMPT}, *for_api(messages)],
            tools=tool_definitions(), temperature=TEMPERATURE, seed=SEED,
        )
        msg = response.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            return finish(msg.content or "")
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls]})
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
                result = call_tool(c.function.name, args, source)
            except Exception as e:  # report the problem to the model instead of crashing the page
                result = {"error": f"{type(e).__name__}: {e}"}
            chart = result.pop(ATTACHMENT, None) if isinstance(result, dict) else None
            if chart and chart not in attachments:
                attachments.append(chart)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, default=str)})
    return finish("Sorry, I couldn't finish that. Could you rephrase?")


def read_env_file(path=None) -> dict:
    """Takes a .env file path; returns its NAME=value pairs (quotes and `export ` removed;
    blank lines and # comments skipped). Returns {} if the file does not exist."""
    values = {}
    path = Path(path or ENV_FILE)
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.removeprefix("export ").partition("=")
        values[name.strip()] = value.strip().strip("'\"")
    return values


def _clean(value) -> str | None:
    """Removes spaces and surrounding quotes, which are easy to paste into a secret by mistake."""
    if value is None:
        return None
    value = str(value).strip().strip("'\"").strip()
    return value or None


def _setting(name: str, secrets, env_file) -> str | None:
    """Looks up a setting in Streamlit secrets, then the environment (e.g. a Codespaces secret), then
    the .env file. Surrounding quotes and spaces are removed."""
    try:
        if secrets is not None and name in secrets:
            return _clean(secrets[name])
    except Exception:  # no secrets file
        pass
    return _clean(os.environ.get(name)) or _clean(read_env_file(env_file).get(name))


def api_key(secrets=None, env_file=None) -> str | None:
    """Returns the OpenAI API key (OPENAI_API_KEY) from Streamlit secrets, the environment or .env."""
    return _setting("OPENAI_API_KEY", secrets, env_file)


def model_name(secrets=None, env_file=None) -> str:
    """Returns the model to use (OPENAI_MODEL from secrets, the environment or .env), else DEFAULT_MODEL."""
    return _setting("OPENAI_MODEL", secrets, env_file) or DEFAULT_MODEL
