"""What-if analysis: change anything about a client's plan and see what happens, or solve for the
value of one input that makes a goal affordable.

    result = run(intake, universe, window, risk_free, changes={...})                  # see the effect
    result = run(intake, universe, window, risk_free, changes={...}, solve_for={...}) # find a value

changes can set any intake variable (annual_savings, savings_until_age, investable_assets,
max_loss, esg_preference, excluded_categories, ...), add_goals / remove_goals / update_goals, set a
risk_tolerance (1-10) directly, change life events and change market assumptions:
    pause_savings: [{"from_age": 35, "to_age": 35}]  (no savings during those ages, e.g. a year off)
    market_shocks: [{"age": 36, "return": -0.30}]   (a crash or boom in the year the client is that age)
    expected_return (real, a year), volatility, inflation (default 2%), first_year_return (a crash
    or boom right away, e.g. -0.30).
The changed plan is rebuilt with the real models (profile -> spec -> portfolio), then simulated
(models/projection.py) and compared with the current plan.

solve_for finds one input that makes a target goal (by name, or "all_essential" for every must-have
goal together) succeed in at least `probability` (default 80%) of simulated futures. It checks
whether a larger or smaller value helps and returns the smallest value that works (e.g. the
youngest age, the least savings) or the largest (e.g. the biggest income). Variables:
    annual_savings, investable_assets, savings_until_age, retirement_age (moves the stop of savings
    and the start of the named income goal together), goal_amount, goal_start_age, goal_end_age.
While searching, the portfolio is held fixed; then the plan is rebuilt at the answer and the search
repeated until the answer stops changing (the portfolio itself depends on the goals). Everything is
in today's dollars. Each result includes a plain-English `answer` sentence.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np

from models.frontier import estimates, risk_return
from models.intake import is_complete, missing, set_values, to_profile
from models.personal import payout_yield
from models.policy_rule import cash_rate_for_horizon
from models.portfolio import build_portfolio, usable_spec
from models.projection import INFLATION_ASSUMPTION, N_PATHS as PLAN_PATHS, simulate
from models.spec import profile_to_spec

CONFIDENCE = 0.80  # "affordable" = met in at least 80% of simulated futures
# The same simulated futures as the dashboard (models/projection.simulate's defaults, 20 years at least): the
# current plan's chances here are exactly the ones get_portfolio, My Profile and the Scenarios page show.
N_PATHS = PLAN_PATHS
SEED = 0  # the same random futures every time, so plans are compared fairly
HORIZONS = (10, 20)  # years at which projected wealth is reported (the last is also the simulation's minimum)
MAX_AGE = 100
ASSUMPTIONS = ("expected_return", "volatility", "inflation", "first_year_return", "pause_savings", "market_shocks")
MAX_REBUILDS = 3  # times the plan is rebuilt at the answer and the search repeated
SOLVE_VARIABLES = ("annual_savings", "investable_assets", "savings_until_age", "retirement_age",
                   "goal_amount", "goal_start_age", "goal_end_age")


# ---- Changing the plan ----
def apply_changes(intake: dict, changes: dict) -> tuple[dict, list]:
    """Takes an intake and changes; returns (changed copy, errors). The original is untouched.
    Goal changes: add_goals (list of goals), remove_goals (names), update_goals ({name: {field: value}});
    names are matched ignoring case. Values are validated by models/intake.py."""
    new = copy.deepcopy(intake)
    changes = dict(changes or {})
    for key in ASSUMPTIONS + ("risk_tolerance",):
        changes.pop(key, None)
    add, remove, update = changes.pop("add_goals", []), changes.pop("remove_goals", []), changes.pop("update_goals", {})
    errors = set_values(new, changes) if changes else []
    if add or remove or update:
        goals = [dict(g) for g in new.get("goals") or []]
        names = {n.strip().lower() for n in remove}
        goals = [g for g in goals if g["name"].strip().lower() not in names]
        for name, fields in update.items():
            match = [g for g in goals if g["name"].strip().lower() == name.strip().lower()]
            if not match:
                errors.append(f"update_goals: no goal named {name!r}")
            for g in match:
                g.update(fields)
        errors += set_values(new, {"goals": goals + list(add)})
    return new, errors


@dataclass
class Plan:
    profile: object
    spec: object
    weights: object  # pd.Series
    expected_return: float  # real, a year
    volatility: float
    mix: dict  # share in each asset class


def build_plan(intake: dict, universe, window, risk_free: float, changes: dict | None = None) -> Plan:
    """Takes a complete intake, the universe, recent daily returns, the cash rate and optional
    changes (risk_tolerance and market assumptions); returns the plan the models would build."""
    changes = changes or {}
    prof = to_profile(intake, universe)
    if changes.get("risk_tolerance") is not None:
        prof = replace(prof, risk_tolerance=float(changes["risk_tolerance"]))
    spec = usable_spec(profile_to_spec(prof), universe, window)
    weights = build_portfolio(window, universe, spec).weights
    rr = risk_return(weights, estimates(window, universe, spec, risk_free))
    inflation = changes.get("inflation", INFLATION_ASSUMPTION)
    # over the client's horizon cash earns the Fed project's rule rate on average, not today's yield
    cash = cash_rate_for_horizon(spec.stats.get("horizon_years", 20), fallback=risk_free)
    payout = 0.0 if prof.reinvest_dividends else payout_yield(weights, universe)  # paid out, not reinvested
    real = (1 + cash + rr["expected_return"] - risk_free - payout) / (1 + inflation) - 1
    mix = weights.groupby(universe.loc[weights.index, "bucket"]).sum().round(3).to_dict()
    return Plan(prof, spec, weights, changes.get("expected_return", real), changes.get("volatility", rr["volatility"]), mix)


# ---- Simulating a plan ----
@dataclass
class Scenario:
    """Events in the future: years without savings, and market shocks at given ages."""

    pauses: list  # [(from_age, to_age)]
    shocks: list  # [(age, return)]
    first_year_return: float | None = None

    @classmethod
    def from_changes(cls, changes: dict) -> "Scenario":
        pauses = [(p["from_age"], p.get("to_age", p["from_age"])) for p in changes.get("pause_savings") or []]
        shocks = [(m["age"], m["return"]) for m in changes.get("market_shocks") or []]
        return cls(pauses, shocks, changes.get("first_year_return"))


NO_EVENTS = Scenario([], [])


def _simulate(profile, plan: Plan, scenario: Scenario = NO_EVENTS, years=max(HORIZONS)):
    until = profile.savings_until_age or profile.age
    savings_years = max(until - profile.age, 0)
    schedule = None
    if scenario.pauses:  # the age during year k (1 = the coming year) is profile.age + k - 1
        schedule = [profile.annual_savings if k <= savings_years and not any(
            a <= profile.age + k - 1 <= b for a, b in scenario.pauses) else 0.0 for k in range(1, MAX_AGE)]
    shocks = {max(1, int(round(age - profile.age))): r for age, r in scenario.shocks}
    return simulate(profile.wealth, profile.goals, profile.age, plan.expected_return, plan.volatility, years,
                    profile.annual_savings, savings_years, n_paths=N_PATHS, seed=SEED,
                    first_year_return=scenario.first_year_return, savings_schedule=schedule, shocks=shocks)


def _probability(sim, profile, target: str) -> float:
    """Chance of the target goal (by name, ignoring case) or of every must-have goal together."""
    if target == "all_essential":
        idx = [i for i, g in enumerate(profile.goals) if g.essential]
        return float(sim.goal_met[:, idx].all(axis=1).mean()) if idx else 1.0
    for i, g in enumerate(profile.goals):
        if g.name.strip().lower() == target.strip().lower():
            return float(sim.goal_met[:, i].mean())
    raise ValueError(f"No goal named {target!r}. Goals: {[g.name for g in profile.goals]}")


def outcomes(profile, plan: Plan, scenario: Scenario = NO_EVENTS) -> dict:
    """Takes a profile, its plan and any future events; returns what a client would want to know."""
    sim = _simulate(profile, plan, scenario)
    wealth = {}
    for h in HORIZONS:
        v = sim.values[:, h]
        wealth[f"in_{h}_years"] = {"median": round(float(np.median(v)), -2),
                                   "range_80pct": [round(float(np.percentile(v, 10)), -2), round(float(np.percentile(v, 90)), -2)]}
    return {
        "goal_probabilities": {g.name: round(float(sim.goal_met[:, i].mean()), 3) for i, g in enumerate(profile.goals)},
        "all_essential_goals_probability": round(_probability(sim, profile, "all_essential"), 3),
        "portfolio_mix": plan.mix,
        "funds_held": len(plan.weights),
        "expected_real_return": round(plan.expected_return, 4),
        "volatility": round(plan.volatility, 4),
        "risk_tolerance_used": round(plan.spec.stats.get("tolerance_used", profile.risk_tolerance), 1),
        "projected_wealth_todays_dollars": wealth,
    }


# ---- Solving for one input ----
def _matches(goal, name) -> bool:
    return goal.name.strip().lower() == (name or "").strip().lower()


def _set(profile, variable: str, value: float, goal: str | None):
    """Returns a copy of the profile with one variable set (the portfolio is not rebuilt)."""
    if variable == "annual_savings":
        return replace(profile, annual_savings=value)
    if variable == "investable_assets":
        return replace(profile, wealth=value)
    if variable == "savings_until_age":
        return replace(profile, savings_until_age=int(round(value)))
    goals = []
    for g in profile.goals:
        if _matches(g, goal):
            if variable == "goal_amount":
                g = replace(g, amount=value)
            elif variable in ("goal_start_age", "retirement_age"):
                start = int(round(value))
                g = replace(g, start=start, end=None if g.end is None else max(g.end, start + 1))
            elif variable == "goal_end_age":
                g = replace(g, end=int(round(value)))
        goals.append(g)
    out = replace(profile, goals=goals)
    if variable == "retirement_age":
        out = replace(out, savings_until_age=int(round(value)))
    return out


def _bounds(profile, variable: str, goal: str | None):
    if variable in ("savings_until_age", "retirement_age", "goal_start_age", "goal_end_age"):
        return int(profile.age) + 1, MAX_AGE, True
    if variable == "goal_amount":
        g = next(x for x in profile.goals if _matches(x, goal))
        return 0.0, max(g.amount * 20, (profile.wealth + profile.annual_savings * 40) * 2), False
    if variable == "annual_savings":
        return 0.0, max(profile.wealth, 1e5) * 2, False
    return 0.0, max(profile.wealth, 1e5) * 20, False  # investable_assets


def _ranges(values: list) -> list:
    """Takes sorted whole numbers; returns them as runs, e.g. [38, 39, 40, 45] -> [[38, 40], [45, 45]]."""
    runs = []
    for v in values:
        if runs and v == runs[-1][1] + 1:
            runs[-1][1] = v
        else:
            runs.append([v, v])
    return runs


def solve(profile, plan: Plan, variable: str, target: str, probability: float = CONFIDENCE,
          goal: str | None = None, scenario: Scenario = NO_EVENTS, low=None, high=None, want: str | None = None) -> dict:
    """Finds the value of `variable` at which `target` succeeds with at least `probability`
    (portfolio held fixed). Ages are checked one by one, because a goal's chance can rise and then
    fall with age (later retirement withdrawals compete with it); money amounts are searched by
    halving, since more savings always helps and a bigger goal always hurts. `want` picks the
    smallest or largest value that works; by default the smallest, except the largest for a goal's
    amount or end age. Returns the value, every age range that works, and all goals' chances at it."""
    if variable not in SOLVE_VARIABLES:
        raise ValueError(f"variable must be one of {SOLVE_VARIABLES}")
    if variable.startswith("goal_") or variable == "retirement_age":
        goal = goal or target
        if not any(_matches(g, goal) for g in profile.goals):
            raise ValueError(f"No goal named {goal!r}. Goals: {[g.name for g in profile.goals]}")
    want = want or ("largest" if variable in ("goal_amount", "goal_end_age") else "smallest")
    lo, hi, integer = _bounds(profile, variable, goal)
    lo, hi = (lo if low is None else low), (hi if high is None else high)

    def p(x):
        prof = _set(profile, variable, x, goal)
        return _probability(_simulate(prof, plan, scenario), prof, target)

    extra = {}
    if integer:
        chances = {x: p(x) for x in range(int(lo), int(hi) + 1)}
        works = [x for x, c in chances.items() if c >= probability]
        if not works:
            best = max(chances, key=chances.get)
            return {"variable": variable, "goal": goal, "value": None, "reachable": False, "target": target,
                    "best_probability": round(chances[best], 3), "best_value": best,
                    "note": f"No value from {lo:g} to {hi:g} reaches {probability:.0%}; the best is "
                            f"{chances[best]:.0%} at {best}."}
        value = min(works) if want == "smallest" else max(works)
        extra["works_for"] = _ranges(works)
    else:
        p_lo, p_hi = p(lo), p(hi)
        if p_lo < probability and p_hi < probability:
            best = hi if p_hi >= p_lo else lo
            return {"variable": variable, "goal": goal, "value": None, "reachable": False, "target": target,
                    "best_probability": round(max(p_lo, p_hi), 3), "best_value": best,
                    "note": f"No value between {lo:,.0f} and {hi:,.0f} reaches {probability:.0%}; the best is "
                            f"{max(p_lo, p_hi):.0%} at {best:,.0f}."}
        good, bad = (hi, lo) if p_hi >= p_lo else (lo, hi)  # good end works; search toward the other end
        if p(bad) >= probability:
            good = bad
        else:
            for _ in range(40):
                if abs(good - bad) <= max(1.0, abs(good) * 1e-3):
                    break
                mid = (good + bad) / 2
                if p(mid) >= probability:
                    good = mid
                else:
                    bad = mid
        value = round(float(good), -1)
        want = "smallest" if p_hi >= p_lo else "largest"
    prof = _set(profile, variable, value, goal)
    sim = _simulate(prof, plan, scenario)
    return {"variable": variable, "goal": goal, "value": value, "reachable": True,
            "meaning": f"{want} value that works", "target": target,
            "probability_reached": round(_probability(sim, prof, target), 3), "probability_required": probability,
            **extra, "goal_probabilities_at_value": {g.name: round(float(sim.goal_met[:, i].mean()), 3)
                                                     for i, g in enumerate(prof.goals)}}


# ---- Plain answers ----
LABELS = {"annual_savings": "yearly savings", "investable_assets": "savings invested today",
          "savings_until_age": "age savings stop", "retirement_age": "retirement age",
          "goal_amount": "amount", "goal_start_age": "age", "goal_end_age": "age payments stop"}


def _fmt(variable: str, value) -> str:
    if variable in ("annual_savings", "investable_assets", "goal_amount"):
        return f"${value:,.0f}"
    return f"{value:g}"


def answer_sentence(solution: dict, probability: float) -> str:
    """Takes a solve result; returns what it means in one sentence."""
    what = LABELS[solution["variable"]]
    if solution.get("goal") and solution["variable"].startswith("goal_"):
        what = f"{what} for '{solution['goal']}'"
    target = "all must-have goals" if solution["target"] == "all_essential" else f"'{solution['target']}'"
    if not solution["reachable"]:
        return (f"No {what} in the range checked lets {target} succeed in {probability:.0%} of simulated futures; "
                f"the best is {solution['best_probability']:.0%} at {_fmt(solution['variable'], solution['best_value'])}.")
    kind = "smallest" if solution["meaning"].startswith("smallest") else "largest"
    text = (f"The {kind} {what} that still lets {target} succeed in at least {probability:.0%} of simulated "
            f"futures is {_fmt(solution['variable'], solution['value'])}.")
    if solution.get("works_for") and len(solution["works_for"]) and (solution["works_for"][0] != solution["works_for"][-1]
                                                                    or solution["works_for"][0][0] != solution["works_for"][0][1]):
        spans = ", ".join(f"{a}" if a == b else f"{a} to {b}" for a, b in solution["works_for"])
        text += f" It works for: {spans}."
    return text


def comparison_sentence(current: dict, changed: dict) -> str:
    """Takes the current and changed plans' outcomes; returns how each goal's chance changes."""
    parts = []
    for name, after in changed["goal_probabilities"].items():
        before = current["goal_probabilities"].get(name)
        parts.append(f"'{name}' {after:.0%}" if before is None else f"'{name}' {before:.0%} -> {after:.0%}")
    return "Chance of each goal, current plan -> changed plan: " + "; ".join(parts) + "."


# ---- Everything together ----
def _apply_solution(intake: dict, variable: str, value, goal: str | None) -> dict:
    """Takes an intake and a solved value; returns the intake with it filled in (for rebuilding)."""
    if variable in ("annual_savings", "investable_assets", "savings_until_age"):
        return apply_changes(intake, {variable: value})[0]
    fields = {"goal_amount": "amount", "goal_start_age": "start_age", "goal_end_age": "end_age",
              "retirement_age": "start_age"}
    changes = {"update_goals": {goal: {fields[variable]: value}}}
    if variable == "retirement_age":
        changes["savings_until_age"] = int(value)
    return apply_changes(intake, changes)[0]


def run(intake: dict, universe, window, risk_free: float, changes: dict | None = None,
        solve_for: dict | None = None) -> dict:
    """Takes the client's intake, the universe, recent daily returns, the cash rate, optional changes
    and an optional solve request {variable, target, goal, probability, want, low, high}; returns the
    current plan's outcomes, the changed plan's outcomes, the solved value if asked, and plain answers."""
    changes = changes or {}
    if not is_complete(intake):
        return {"error": "Profile incomplete", "still_needed": [f.name for f in missing(intake, include_optional=False)]}
    new_intake, errors = apply_changes(intake, changes)
    if errors:
        return {"error": "Some changes were not valid", "errors": errors}
    if not is_complete(new_intake):
        return {"error": "The changed plan is incomplete",
                "still_needed": [f.name for f in missing(new_intake, include_optional=False)]}
    scenario = Scenario.from_changes(changes)
    base_plan = build_plan(intake, universe, window, risk_free)
    current = outcomes(base_plan.profile, base_plan)
    out = {"current_plan": current, "assumptions": {
        "money": "today's dollars",
        "affordable_means": f"met in at least {CONFIDENCE:.0%} of {N_PATHS} simulated futures",
        "inflation": changes.get("inflation", INFLATION_ASSUMPTION)}}
    plan = build_plan(new_intake, universe, window, risk_free, changes) if changes else base_plan

    if solve_for:
        prob = solve_for.get("probability") or CONFIDENCE
        args = dict(target=solve_for.get("target") or "all_essential", probability=prob, goal=solve_for.get("goal"),
                    scenario=scenario, low=solve_for.get("low"), high=solve_for.get("high"), want=solve_for.get("want"))
        solution = solve(plan.profile, plan, solve_for["variable"], **args)
        for _ in range(MAX_REBUILDS):  # the portfolio depends on the goals: rebuild at the answer and re-solve
            if not solution["reachable"]:
                break
            plan = build_plan(_apply_solution(new_intake, solution["variable"], solution["value"], solution.get("goal")),
                              universe, window, risk_free, changes)
            again = solve(plan.profile, plan, solve_for["variable"], **args)
            if again.get("value") == solution["value"]:
                break
            solution = again
        solution["answer"] = answer_sentence(solution, prob)
        out["solution"] = solution
        changes = changes or {"solved": True}  # report the plan at the answer
    if changes:
        changed = outcomes(plan.profile, plan, scenario)
        out["changed_plan"] = changed
        out["comparison"] = comparison_sentence(current, changed)
    return out
