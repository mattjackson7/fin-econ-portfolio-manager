"""The Fed project's interest-rate rule ("our rule", the critically damped "spring"), used here.

If the Fed followed a public rule, anyone could compute the policy rate from the latest data:

    rate = r* + inflation + phi_pi x (inflation - 2) - phi_n x (unemployment - natural unemployment)

with r* the neutral real rate and phi_pi = 0.90, phi_n = 2.33 from the Fed project. Three uses here:

  rule_rate / current()   today's rule rate from the latest data (FRED, data/macro.csv)
  data_to_rate()          how a surprise in the data moves the rate: +1 point of inflation raises it
                          1 + phi_pi = 1.90 points, +1 point of unemployment lowers it phi_n = 2.33
                          (used for macro scenarios in models/macro.py)
  path() / average_rate() the expected path of the rate from today's gaps, using the Fed project's
                          model of the economy (no new shocks); its average over a horizon is a
                          better long-run cash rate than today's T-bill yield
  signal()                the rule rate each day as it could have been known at the time (data are
                          published with a lag), for the macro-review trigger and the shock watcher;
                          computed from data/macro.csv, so it updates when the data do

The parameters and the rule's history come from a pinned copy of the Fed project's results
(data/fed_project/, made by data/load_fed_project.py). Everybody can compute this rule, so its
forecasts are already in market prices: it explains what moves rates, it doesn't predict returns.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd

DIR = Path(__file__).resolve().parents[1] / "data" / "fed_project"
INFLATION_TARGET = 2.0


@lru_cache(maxsize=1)
def params() -> dict:
    """Returns the rule's parameters (sho_params.json, key "sho")."""
    return json.loads((DIR / "sho_params.json").read_text())["sho"]


def history() -> pd.DataFrame:
    """Returns the Fed project's quarterly table (dates are quarter starts): actual fed funds rate,
    inflation, unemployment, natural unemployment (u_star), neutral rate (rstar) and our rule (sho)."""
    return pd.read_csv(DIR / "comparison.csv", parse_dates=["date"], index_col="date")


def rule_rate(inflation: float, unemployment: float, natural_unemployment: float, r_star: float,
              floor: bool = True) -> float:
    """Takes inflation, unemployment, natural unemployment and r* (all in %); returns the rule's
    policy rate in % (floored at zero unless floor=False)."""
    p = params()
    x, n = inflation - INFLATION_TARGET, unemployment - natural_unemployment
    rate = r_star + inflation + p["phi_pi"] * x - p["phi_n"] * n
    return max(rate, 0.0) if floor else rate


def data_to_rate(inflation_change: float = 0.0, unemployment_change: float = 0.0) -> float:
    """Takes surprises in inflation and unemployment (percentage points); returns the change in the
    rule's policy rate (points). Inflation counts once directly and again through the gap."""
    p = params()
    return (1 + p["phi_pi"]) * inflation_change - p["phi_n"] * unemployment_change


@dataclass(frozen=True)
class RuleNow:
    rate: float  # %, the rule's rate today
    actual: float  # %, the fed funds rate today
    inflation: float
    unemployment: float
    natural_unemployment: float
    r_star: float
    as_of: date

    @property
    def gap(self) -> float:
        """Rule minus actual, in points: how far the Fed is from the rule."""
        return self.rate - self.actual


def current(macro: pd.DataFrame | None = None) -> RuleNow:
    """Returns today's rule rate from the latest quarter in data/macro.csv, with r* (and, if the
    macro file has none, natural unemployment) from the Fed project's latest quarter."""
    if macro is None:
        from models.macro import load_macro
        macro = load_macro()
    last = macro.dropna(subset=["inflation", "unemployment"]).iloc[-1]
    hist = history().dropna(subset=["rstar"]).iloc[-1]
    u_star = last.get("natural_unemployment")
    u_star = float(hist["u_star"]) if u_star is None or pd.isna(u_star) else float(u_star)
    rate = rule_rate(last["inflation"], last["unemployment"], u_star, float(hist["rstar"]))
    return RuleNow(rate, float(last["policy_rate"]), float(last["inflation"]), float(last["unemployment"]),
                   u_star, float(hist["rstar"]), macro.dropna(subset=["inflation"]).index[-1].date())


def path(now: RuleNow | None = None, quarters: int = 40, anchored: bool = True) -> pd.DataFrame:
    """Takes today's rule inputs; returns the expected quarterly path with no new shocks, from the
    Fed project's model: inflation gap x' = alpha x - h n, unemployment gap n' = rho n + g z, with
    the rule setting the real-rate gap z = phi_pi x - phi_n n and the rate = r* + 2 + x + z
    (floored at zero). anchored=True uses the post-1985 inflation persistence alpha."""
    now = now or current()
    p = params()
    alpha = p["alpha"] if anchored else 1.0
    x, n = now.inflation - INFLATION_TARGET, now.unemployment - now.natural_unemployment
    rows = []
    for q in range(quarters + 1):
        z = p["phi_pi"] * x - p["phi_n"] * n
        rows.append({"quarter": q, "inflation": INFLATION_TARGET + x, "unemployment_gap": n,
                     "rate": max(now.r_star + INFLATION_TARGET + x + z, 0.0)})
        x, n = alpha * x - p["h"] * n, p["rho"] * n + p["g"] * z
    return pd.DataFrame(rows).set_index("quarter")


def long_run_rate(now: RuleNow | None = None) -> float:
    """The rule's rate once the economy is back on target: r* + 2 (%)."""
    return (now or current()).r_star + INFLATION_TARGET


def average_rate(years: float, now: RuleNow | None = None) -> float:
    """Takes a horizon in years; returns the average rule rate over it (%), following the expected
    path and then the long-run rate. A cash rate that suits long horizons better than today's yield."""
    now = now or current()
    quarters = max(int(round(years * 4)), 1)
    p = path(now, quarters=min(quarters, 400))["rate"]
    return float(p.iloc[:quarters].mean())


def quarterly_rule(macro: pd.DataFrame | None = None) -> pd.DataFrame:
    """Returns, for each quarter in data/macro.csv (dates are quarter ends), the rule rate computed
    from that quarter's inflation, unemployment and natural unemployment, with r* from the Fed
    project (the latest value carried forward), next to the actual policy rate. Updates whenever
    macro.csv does."""
    if macro is None:
        from models.macro import load_macro
        macro = load_macro()
    hist = history()
    r_star = hist["rstar"].dropna()
    r_star.index = r_star.index + pd.offsets.QuarterEnd(0)  # quarter start -> quarter end
    m = macro.dropna(subset=["inflation", "unemployment"]).copy()
    u_star = m["natural_unemployment"] if "natural_unemployment" in m else pd.Series(index=m.index, dtype=float)
    hist_u = hist["u_star"].dropna()
    hist_u.index = hist_u.index + pd.offsets.QuarterEnd(0)
    m["natural_unemployment"] = u_star.fillna(hist_u.reindex(m.index, method="ffill"))
    m["r_star"] = r_star.reindex(r_star.index.union(m.index)).ffill().reindex(m.index)
    m = m.dropna(subset=["natural_unemployment", "r_star"])
    m["rule"] = [rule_rate(r.inflation, r.unemployment, r.natural_unemployment, r.r_star) for r in m.itertuples()]
    return m[["policy_rate", "inflation", "unemployment", "natural_unemployment", "r_star", "rule"]]


def signal(dates: pd.DatetimeIndex, macro: pd.DataFrame | None = None) -> pd.Series:
    """Takes trading days; returns the rule rate (%) as it could have been known on each day: each
    quarter's value becomes known about a month after the quarter ends (data are published late)."""
    q = quarterly_rule(macro)["rule"]
    known = pd.Series(q.values, index=q.index + pd.DateOffset(months=1)).sort_index()
    return known.reindex(known.index.union(dates)).ffill().reindex(dates)


def cash_rate_for_horizon(years: float, fallback: float | None = None) -> float | None:
    """Takes a horizon in years (capped at 1-40); returns the rule's average rate over it as a
    fraction, for long-run projections; `fallback` if the Fed project's files aren't available."""
    try:
        return average_rate(min(max(float(years), 1.0), 40.0)) / 100
    except (FileNotFoundError, KeyError, ValueError, IndexError):
        return fallback
