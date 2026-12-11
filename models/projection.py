"""Projected growth and the chance of meeting each goal, by simulation.

We simulate many possible futures, one year at a time. Each year the portfolio earns a random
return drawn with its expected return and volatility (lognormal, so it can't fall below -100%),
the client's yearly savings are added, and any goal payments due that year are paid out
(must-have goals first). A goal is met in a future if every one of its payments could be paid
in full. Its probability is the share of futures in which it was met.

Everything is in today's dollars, like the goals: the expected return is converted to a real
return by assuming inflation runs at the Fed's 2% target. The portfolio is held as it is today
for the whole period (no glide path), which is a simplification to state.

    sim = simulate(wealth=120_000, goals=profile.goals, age=32, expected_return=0.05,
                   volatility=0.12, years=20, annual_savings=20_000, savings_years=30)
    growth_projection(sim, horizon=10)     # median and likely range by year
    goal_probabilities(sim)                # [(goal name, probability), ...]
"""
from dataclasses import dataclass

import numpy as np

INFLATION_ASSUMPTION = 0.02  # the Fed's target; used to turn nominal returns into real ones
N_PATHS = 2000
LIKELIHOOD = 0.8  # the "likely range" covers the middle 80% of outcomes


def real_return(nominal: float, inflation: float = INFLATION_ASSUMPTION) -> float:
    """Takes a nominal annual return; returns the real (after-inflation) annual return."""
    return (1 + nominal) / (1 + inflation) - 1


def nominal_amount(amount: float, years: float, inflation: float = INFLATION_ASSUMPTION) -> float:
    """Takes an amount in today's dollars and how many years from now it is paid; returns the same buying
    power in the dollars of that year (e.g. $400,000 in 20 years at 2% inflation is about $594,000).
    Goals are simulated in today's dollars, so this is only for saying what a goal means in future dollars."""
    return float(amount) * (1 + inflation) ** max(float(years), 0.0)


@dataclass
class Simulation:
    values: np.ndarray  # paths x (years + 1): value at the end of each year, today first
    goal_names: list
    goal_met: np.ndarray  # paths x goals: True where every payment of the goal was made in full
    median_return: float  # median yearly return of the portfolio (real)


def _lognormal(expected_return: float, volatility: float):
    """Returns (m, s) of log(1 + return) so that returns have the given mean and volatility."""
    s2 = np.log(1 + volatility ** 2 / (1 + expected_return) ** 2)
    return np.log(1 + expected_return) - s2 / 2, np.sqrt(s2)


def simulate(wealth: float, goals: list, age: float, expected_return: float, volatility: float,
             years: int, annual_savings: float = 0.0, savings_years: int = 0,
             n_paths: int = N_PATHS, seed: int = 0, first_year_return: float | None = None,
             savings_schedule=None, shocks: dict | None = None) -> Simulation:
    """Takes today's wealth, the client's goals (models.goals.Goal), their age, the portfolio's
    real expected return and volatility, how many years to project, and yearly savings; returns a
    Simulation. It runs at least until the last goal payment so every goal can be judged.
    first_year_return, if given, replaces every future's first-year return (e.g. -0.30 for a crash
    right away), to test the order in which good and bad years arrive. shocks does the same for any
    year: {year number from now (1 = next year): return}. savings_schedule, if given, is the amount
    saved in each year from now (replacing annual_savings and savings_years), e.g. to skip a year."""
    last_goal_year = 0
    flows = []  # per goal: {year: amount due}
    for g in goals:
        times, amounts = g.cash_flows(age)
        due = {}
        for t, a in zip(times, amounts):
            year = max(1, int(np.ceil(t)))  # a payment during year k is paid at the end of year k
            due[year] = due.get(year, 0.0) + a
        flows.append(due)
        last_goal_year = max([last_goal_year, *due])
    horizon = max(years, last_goal_year)
    order = sorted(range(len(goals)), key=lambda i: not goals[i].essential)  # must-have goals first

    m, s = _lognormal(expected_return, volatility)
    rng = np.random.default_rng(seed)
    growth = np.exp(m + s * rng.standard_normal((n_paths, horizon)))
    for year, r in {**({1: first_year_return} if first_year_return is not None else {}), **(shocks or {})}.items():
        if 1 <= year <= horizon:
            growth[:, year - 1] = 1 + r
    values = np.empty((n_paths, horizon + 1))
    values[:, 0] = wealth
    met = np.ones((n_paths, len(goals)), dtype=bool)
    v = np.full(n_paths, float(wealth))
    for k in range(1, horizon + 1):
        v = v * growth[:, k - 1]
        if savings_schedule is not None:
            v = v + (savings_schedule[k - 1] if k - 1 < len(savings_schedule) else 0.0)
        elif k <= savings_years:
            v = v + annual_savings
        for i in order:
            due = flows[i].get(k, 0.0)
            if due:
                met[:, i] &= v >= due
                v = np.maximum(v - due, 0.0)
        values[:, k] = v
    return Simulation(values, [g.name for g in goals], met, float(np.exp(m) - 1))


def growth_projection(sim: Simulation, horizon: int, likelihood: float = LIKELIHOOD) -> dict:
    """Takes a Simulation and a number of years; returns, for year 0 (today) to `horizon`, the
    median value and the range holding the middle `likelihood` share of outcomes."""
    v = sim.values[:, : horizon + 1]
    tail = (1 - likelihood) / 2 * 100
    return {"years": list(range(horizon + 1)), "median": np.median(v, axis=0).tolist(),
            "lower": np.percentile(v, tail, axis=0).tolist(),
            "upper": np.percentile(v, 100 - tail, axis=0).tolist(),
            "likelihood": likelihood, "median_return": sim.median_return}


def goal_probabilities(sim: Simulation) -> list:
    """Takes a Simulation; returns [(goal name, probability of meeting it)] in the goals' order."""
    return [(name, float(sim.goal_met[:, i].mean())) for i, name in enumerate(sim.goal_names)]
