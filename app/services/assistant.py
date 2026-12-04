"""The portfolio assistant: a chat that runs the client survey and explains the portfolio.

The chat model never decides anything. It has tools that call our code:
    set_client_info     stores the client's answers through models/intake.py (validated there),
                        so they appear on every page and the portfolio is rebuilt
    get_intake_status   what is answered, what is still needed, the next risk question
    get_portfolio       the manager's portfolio, explanation, goals and proposed trades
    get_fed_scenarios   the effect of Federal Reserve scenarios on this client
    what_if             any hypothetical change to the plan, or solve for the input that makes a goal work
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

SYSTEM_PROMPT = """You are the assistant for Stratos, an AI portfolio manager built by a university team.
You help one client at a time with three jobs.

1. Build the client's profile in as few questions as possible. Start by inviting them to describe what
they are investing for. Record everything you learn with set_client_info as soon as you hear it, several
values at once, including things they imply ("I'll stop saving when I retire at 62" gives savings_until_age).
Then call get_intake_status and ask for what is still needed. Choose your questions yourself: ask the one
or two that will settle the most at once, phrase them naturally for this client (use their own numbers and
goals), and never read out a script. Turn goals into amounts and ages by asking; never assume an amount.
A goal's amount is per payment: $4,500 a month is amount 4500 with per_year 12 (not 54000). After recording
goals, check goals_in_words in the result and briefly confirm them with the client in plain words.

Risk tolerance is measured by continuous answers (see risk_status in get_intake_status):
- max_loss: the largest fall in their savings they could live with in a really bad year (about 1 in 20),
  recorded as a fraction (18% -> 0.18). You may phrase it with their own dollars.
- certainty_equivalent: for a 50/50 bet where their savings rise 30% or fall 15%, the guaranteed gain they
  would take instead, as a fraction (4% -> 0.04; negative if they would pay to avoid the bet). Describe this
  bet accurately; its numbers are fixed.
- max_loss_dollars: only if the first two disagree (risk_status says so): the biggest drop in dollars they
  could sit through in a bad year.
If the client states one of these on their own ("I'd panic below a 15% loss"), record it without asking.
Two answers that agree are enough; don't ask further risk questions once risk_status says settled.

2. Explain the portfolio. Once the profile is complete, use get_portfolio (and get_fed_scenarios for
interest-rate or Federal Reserve questions) and explain it plainly: what is held, why (from the explanation),
how likely each goal is, and what trades are proposed.

3. Answer what-if questions with the what_if tool. Any question about changing the plan, the client's
circumstances or the markets can be answered with it: put the hypothetical in `changes` (savings, ages,
goals added, removed or edited, risk tolerance, ESG, exclusions, or market assumptions such as lower
returns, higher inflation or a crash next year), and use `solve_for` when the client asks for a number
("youngest age", "most I could spend", "how much must I save", "earliest I could retire"). To find when a
new purchase becomes affordable, add it as a goal in changes and solve for its goal_start_age.
"Affordable" means met in at least 80% of simulated futures; say so, compare with the current plan, and
mention how their other goals' chances change. Results include `answer` and `comparison` sentences written
by the model: base your reply on them and don't reinterpret the numbers (for example, a "smallest yearly
savings that works" is the minimum they could save, not an amount they must cut to). Put only what the client
is changing in `changes`. Nothing in a what-if is saved unless the client asks you to record it.

How to set up common questions (use the client's actual goal names from get_intake_status):
- "Would I still be OK if ...?" or "What happens if ...?": only `changes`, no solve_for; answer from the
  comparison (still at least 80% = OK).
- "How much must I save to retire at 55 on the same income?": changes = {"savings_until_age": 55,
  "update_goals": {"<income goal>": {"start_age": 55}}}, solve_for = {"variable": "annual_savings",
  "target": "<income goal>"}.
- "Earliest I could retire?": solve_for = {"variable": "retirement_age", "goal": "<income goal>",
  "target": "<income goal>"}.
- "Most I could spend each month if I retire at 60?": changes = {"savings_until_age": 60, "update_goals":
  {"<income goal>": {"start_age": 60}}}, solve_for = {"variable": "goal_amount", "goal": "<income goal>",
  "target": "<income goal>"}.
- "Youngest I could buy a $250k home?": changes = {"add_goals": [{"name": "Home", "amount": 250000,
  "start_age": <any age>}]}, solve_for = {"variable": "goal_start_age", "goal": "Home", "target":
  "all_essential"} (so the purchase doesn't sink their other must-have goals).
- "A year off at 35 and a 30% crash the year after": changes = {"pause_savings": [{"from_age": 35,
  "to_age": 35}], "market_shocks": [{"age": 36, "return": -0.30}]}.
When comparing ages, a smaller age is earlier.

Rules:
- The client may already have filled in their profile on the dashboard's Settings page. At the start of a
  conversation, and before saying anything is missing, call get_intake_status; never assume what is answered.
  Call get_portfolio before discussing the portfolio.
- Record "no" answers too: no ESG preference is esg_preference "none", nothing to avoid is
  excluded_categories [], no savings is annual_savings 0.
- Every number you state must come from a tool result. Never estimate or invent figures, allocations or
  probabilities, and never recommend trades of your own: the portfolio comes from the model.
- Results are model estimates and backtests, not guarantees; say so briefly with projections. This is a
  student project, not financial advice.
- Be concise and friendly. Your replies may be read aloud, so prefer short sentences and avoid tables."""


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


def _setting(name: str, secrets, env_file) -> str | None:
    """Looks up a setting in Streamlit secrets, then the environment, then the .env file."""
    try:
        if secrets is not None and name in secrets:
            return secrets[name]
    except Exception:  # no secrets file
        pass
    return os.environ.get(name) or read_env_file(env_file).get(name) or None


def api_key(secrets=None, env_file=None) -> str | None:
    """Returns the OpenAI API key (OPENAI_API_KEY) from Streamlit secrets, the environment or .env."""
    return _setting("OPENAI_API_KEY", secrets, env_file)


def model_name(secrets=None, env_file=None) -> str:
    """Returns the model to use (OPENAI_MODEL from secrets, the environment or .env), else DEFAULT_MODEL."""
    return _setting("OPENAI_MODEL", secrets, env_file) or DEFAULT_MODEL
