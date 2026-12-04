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
from models.intake import json_schema, missing, summary
from services import profile

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # repo root; ignored by git
DEFAULT_MODEL = "gpt-4.1"  # override with OPENAI_MODEL (in .env, a secret or the environment)
MAX_TOOL_ROUNDS = 8  # stop a turn if the model keeps calling tools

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
- The client's answers (age, savings, goals, risk evidence, ESG preference, exclusions) become a policy: their
  horizon is the value-weighted time until goals are paid; equity is capped from 20% at a 0-year horizon to 90%
  at 30+ years; risk tolerance is lowered if their goals couldn't afford a big loss (risk capacity); ESG and
  exclusions become limits.
- Expected returns are equilibrium returns: the returns that would make a standard 60/35/5 stock/bond/real-asset
  portfolio optimal, so the model never chases recent winners. Risk is estimated from the last two years of
  daily returns with Ledoit-Wolf shrinkage. Mean-variance optimization then picks the mix within the limits,
  from about 65 US-listed ETFs (near-identical duplicates removed); positions under 2% are dropped.
- The portfolio is reviewed every quarter, immediately after a 10% fall, and rebalanced if 5% drifts from
  target. Backtests since 2007 compare clients with 60/40, equal weight, minimum variance and Markowitz.
- Goal chances come from simulating 1,000-2,000 possible futures in today's dollars (inflation 2%).
- The Fed link estimates each fund's sensitivity to interest rates, inflation and unemployment.

TOOLS AND NUMBERS:
- Numbers about this client (their portfolio, chances, projections, performance, what-ifs) must come from a
  tool result. Never estimate them yourself, and never recommend trades or allocations of your own.
- General finance knowledge (what an ETF or a bond is, how diversification or compounding works, the pros
  and cons of paying down debt vs investing, what the Fed does) you may explain from your own knowledge.
  If you mention a general market figure, say it is a rough historical rule of thumb, not a forecast.
- get_intake_status: what's recorded and what's still needed. Call it at the start of a conversation and
  before saying anything is missing (the client may have filled things in on the Settings page).
- set_client_info: record values. get_portfolio: their portfolio, explanation, goal chances, trades.
- what_if: any hypothetical or "how much / what age" question (see below). lookup_funds: facts about any
  fund (what it is, its category, cost, ESG score, whether the client holds it, why a fund isn't used).
- get_performance: how their (demo) account has done, vs 60/40 (returns and statistics for both), and
  backtests through past crises.
- "Why do I hold X?": combine lookup_funds with get_portfolio's explanation. The model starts from a
  reference portfolio that holds each fund roughly in proportion to its size (reference_portfolio_share), so
  big funds get bigger expected returns; the optimizer then adjusts for the client's risk and limits.
- Only make comparisons the tool results support (e.g. don't say their portfolio is less volatile than
  60/40 unless both volatilities are in the result).
- get_fed_scenarios: interest-rate and Federal Reserve questions.

FILLING IN THE PROFILE:
- Record every value you can as soon as you can, including implied ones and simple arithmetic: "I'm 29 and
  want to retire in 30 years" means retiring at 59; "I save 20% of my $90k salary" is annual_savings 18000;
  "I'll stop saving when I retire" sets savings_until_age to the retirement age. Record "no" answers too
  (no ESG preference = esg_preference "none", nothing to avoid = excluded_categories [], no savings = 0).
- Translate indirect statements into the closest variable instead of insisting on exact wording; if you
  inferred or rounded something, record it and confirm it in plain words. Only ask when you can't infer a
  value, one or two things at a time, in your own words. Never read questions out of a script.
- Goals: amounts are per payment ($4,500 a month = amount 4500, per_year 12) and monthly payments need an
  end age; if the client gives no amount or end age, ask or suggest one to confirm. Check goals_in_words.
- Risk tolerance comes from evidence of any kind (risk_status.any_of_these_kinds_counts); two kinds that
  agree are enough, so use what they've already said: "hoping for 8% a year" = target_return 0.08; "about
  70% in stocks" = stock_share 0.7; "a 20% drop would stress me" = max_loss 0.2; "I'm maybe a 7" =
  self_rating 7; "losing $30k is my limit" = max_loss_dollars 30000. Record what they expressed, never your
  own guess of their tolerance. If evidence disagrees, say so gently and ask for one more kind.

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
next step or question if it helps. Replies may be read aloud, so avoid tables and long lists. Model figures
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


def _status() -> dict:
    intake = profile.intake()
    todo = missing(intake)
    out = {
        "answered": summary(intake),
        "still_needed": [{"variable": f.name, "required": f.name in profile.missing_required(),
                          "question": f.question} for f in todo],
        "complete": not profile.missing_required(),
    }
    out["risk_status"] = profile.risk_status()
    return out


def _portfolio(source) -> dict:
    if profile.missing_required():
        return {"error": "Information incomplete", "still_needed": profile.missing_required()}
    a = source.assessment()
    opt = source.optimization(profile.intake())
    return {
        "summary": a.headline if a else None,
        "explanation": list(opt.explanation) if opt else [],
        "expected_return": opt.optimized.expected_return if opt else None,
        "volatility": opt.optimized.volatility if opt else None,
        "holdings": [{"ticker": h.ticker, "name": h.name, "weight": round(h.weight, 4), "value": round(h.value or 0),
                      "return_since_purchase": round(h.realized_return or 0, 4)} for h in source.holdings()],
        "goal_probabilities": {g.name: round(g.probability, 3) for g in source.goal_outlook(profile.intake())},
        "proposed_trades": [{"ticker": t.ticker, "from": round(t.current_weight, 4), "to": round(t.target_weight, 4),
                             "reason": t.reason} for t in source.proposed_trades()],
        "notes": ["Figures are model estimates and backtests (values in dollars, returns as fractions).",
                  "The account is a demo: the client's money run by the manager since 2024, scaled to today's value."],
    }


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


def call_tool(name: str, arguments: dict, source) -> dict:
    """Takes a tool name, its arguments and the data source; runs it and returns a JSON-able result."""
    if name == "set_client_info":
        updates = arguments.get("updates", {})
        errors = profile.update(updates)
        out = {"stored": [k for k in updates if not any(e.startswith(f"{k}:") for e in errors)],
               "errors": errors, **_status()}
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
def run_turn(client, model: str, messages: list[dict], source) -> str:
    """Takes an OpenAI client (or a stand-in), the model name, the conversation so far (which is
    extended in place with the model's tool calls and results) and the data source; runs tools
    until the model answers in text, and returns that text."""
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=model, messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
            tools=tool_definitions(),
        )
        msg = response.choices[0].message
        calls = msg.tool_calls or []
        if not calls:
            messages.append({"role": "assistant", "content": msg.content or ""})
            return msg.content or ""
        messages.append({"role": "assistant", "content": msg.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls]})
        for c in calls:
            try:
                args = json.loads(c.function.arguments or "{}")
                result = call_tool(c.function.name, args, source)
            except Exception as e:  # report the problem to the model instead of crashing the page
                result = {"error": f"{type(e).__name__}: {e}"}
            messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(result, default=str)})
    text = "Sorry, I couldn't finish that. Could you rephrase?"
    messages.append({"role": "assistant", "content": text})
    return text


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
