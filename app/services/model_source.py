"""The connected data source: every figure the dashboard draws, computed by models/.

Implements the PortfolioSource methods (source.py) and returns the contracts in contracts.py.

Client-specific figures need a complete intake (services/profile.py); until then they return
None or an empty list and the pages show their empty states. The account is a demo account
(models/account.py): the client's money run by the manager since the start of 2024, scaled so
today's value is the amount they entered. Backtest tables come from report/results/.

Slow work is cached: shared data once per session (st.cache_resource), and each client's
figures once per distinct set of answers (st.cache_data, keyed by the intake).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from models import account as acc
from models.estimation import daily_returns, reference_weights
from models.frontier import efficient_frontier, estimates, risk_return
from models.intake import is_complete, to_profile
from models.macro import estimate_sensitivities, load_macro, market_betas, scenario_betas, scenario_impact, standard_scenarios
from models.metrics import performance_summary
from models.portfolio import REFERENCE_MIX, build_portfolio, make_client_strategy
from models.projection import goal_probabilities, growth_projection, real_return, simulate
from models.spec import profile_to_spec
from models.universe import PRICES_FILE, load_universe
from services import profile
from services.contracts import (
    HORIZONS, PERIODS, Assessment, EfficientFrontier, Exposure, GoalOutlook, GrowthProjection, Holding,
    Optimization, PerformanceHistory, PortfolioValue, ProposedTrade, RealizedStats, RiskReturn, Slice,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "report" / "results"
WINDOW = 504  # two years of daily returns, as in the backtests
BENCHMARK = {"SPY": 0.6, "AGG": 0.4}  # the 60/40 line drawn beside realized performance
SHOCK_AWARE = " (shock-aware)"


def available() -> bool:
    """True when the data files the models need are present."""
    return PRICES_FILE.exists() and (ROOT / "data" / "macro.csv").exists()


@st.cache_resource(show_spinner=False)
def _market() -> dict:
    """Loads the data every client shares: universe, returns, cash rate, fund sensitivities."""
    universe = load_universe()
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    returns = daily_returns(prices)
    macro = load_macro()
    betas = scenario_betas(estimate_sensitivities(prices, macro), universe, market_betas(prices))
    return {"universe": universe, "returns": returns, "risk_free": float(macro["policy_rate"].iloc[-1]) / 100,
            "betas": betas}


@dataclass
class ClientFigures:
    account: acc.Account
    target: pd.Series  # what the manager would hold today
    explanation: list
    current_rr: dict
    target_rr: dict
    frontier: pd.DataFrame
    risk_free: float
    projections: dict  # horizon -> growth_projection
    goals: list  # [(name, probability)]
    scenarios: dict  # name -> portfolio impact


@st.cache_data(show_spinner="Running the portfolio model...", max_entries=20)
def _client(intake_json: str) -> ClientFigures:
    """Takes the client's answers (as JSON, so they can key the cache); returns every figure."""
    m = _market()
    universe, returns = m["universe"], m["returns"]
    answers = json.loads(intake_json)
    prof = to_profile(answers, universe)
    spec = profile_to_spec(prof)

    account = acc.simulate_account(returns, make_client_strategy(universe, spec), prof.wealth)
    window = returns.iloc[-WINDOW:]
    result = build_portfolio(window, universe, spec, account.weights)
    est = estimates(window, universe, spec, m["risk_free"])
    current_rr, target_rr = risk_return(account.weights, est), risk_return(result.weights, est)

    savings_years = max((prof.savings_until_age or prof.age) - prof.age, 0)
    sim = simulate(prof.wealth, prof.goals, prof.age, real_return(current_rr["expected_return"]),
                   current_rr["volatility"], max(HORIZONS), prof.annual_savings, savings_years)
    scenarios = {name: scenario_impact(m["betas"], account.weights, shock)["portfolio"]
                 for name, shock in standard_scenarios().items()}
    return ClientFigures(
        account=account, target=result.weights, explanation=result.explanation, current_rr=current_rr,
        target_rr=target_rr, frontier=efficient_frontier(est, spec), risk_free=m["risk_free"],
        projections={h: growth_projection(sim, h) for h in HORIZONS}, goals=goal_probabilities(sim),
        scenarios=scenarios,
    )


def _rr(d: dict) -> RiskReturn:
    return RiskReturn(expected_return=d["expected_return"], volatility=d["volatility"], sharpe=d["sharpe"])


def _results(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def _strategy_rows(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Keeps the shock-aware clients (named without the suffix) and the benchmarks."""
    names = df[column]
    keep = names.str.endswith(SHOCK_AWARE) | names.str.startswith("Benchmark")
    out = df[keep].copy()
    out[column] = out[column].str.replace(SHOCK_AWARE, "", regex=False).str.replace("Benchmark: ", "", regex=False)
    return out


class ModelSource:
    """Every dashboard figure from models/ (see the module docstring)."""

    connected = True

    def _figures(self) -> ClientFigures | None:
        answers = profile.intake()
        if not is_complete(answers):
            return None
        return _client(json.dumps(answers, sort_keys=True, default=str))

    def whatif_context(self):
        """For what-if questions: (universe, recent daily returns, cash rate)."""
        m = _market()
        return m["universe"], m["returns"].iloc[-WINDOW:], m["risk_free"]

    def fund_info(self, tickers=None, category=None) -> list[dict]:
        """For the assistant: facts about funds in the universe (by ticker or category), and the
        client's current weight in each if their profile is complete."""
        u = _market()["universe"]
        usable = u[u["duplicate_of"].fillna("") == ""]
        ref = reference_weights(usable, REFERENCE_MIX)  # the portfolio the model's expected returns start from
        rows = u
        if tickers:
            rows = u.loc[[t for t in (x.upper() for x in tickers) if t in u.index]]
        elif category:
            rows = u[(u["category"] == category) | (u["bucket"] == category)]
        f = self._figures()
        held = f.account.weights if f is not None else None
        out = []
        for t, r in rows.head(25).iterrows():
            info = {"ticker": t, "name": r["name"], "asset_class": r["bucket"], "category": r["category"],
                    "expense_ratio_pct": None if pd.isna(r.get("expense_ratio")) else float(r["expense_ratio"]),
                    "esg_score": None if pd.isna(r.get("esg_score")) else round(float(r["esg_score"]), 1),
                    "fund_size_millions": None if pd.isna(r.get("total_net_assets")) else round(float(r["total_net_assets"])),
                    "used_by_optimizer": not (r.get("duplicate_of") or ""),
                    "reference_portfolio_share": round(float(ref.get(t, 0.0)), 4),
                    "duplicate_of": r.get("duplicate_of") or None}
            if held is not None:
                info["client_weight"] = round(float(held.get(t, 0.0)), 4)
            out.append(info)
        return out

    def performance_report(self) -> dict | None:
        """For the assistant: the demo account's value and returns, realized statistics, the 60/40
        comparison, and backtest results for the example clients and benchmarks."""
        value = self.value()
        if value is None:
            return None
        report = {"account_value": round(value.value), "as_of": str(value.as_of),
                  "returns_by_period": {p: round(r, 4) for p, r in value.returns.items()}}
        for p in ("YTD", "1Y", "ALL"):
            perf, stats = self.performance(p), self.realized_stats(p)
            if perf is not None and perf.benchmark is not None:
                report[f"vs_60_40_{p}"] = {"portfolio": round(float(perf.cumulative.iloc[-1]), 4),
                                           "60/40": round(float(perf.benchmark.iloc[-1]), 4)}
                bench_daily = (1 + perf.benchmark).pct_change().fillna(perf.benchmark.iloc[0])
                if len(bench_daily) > 1:
                    b = performance_summary(bench_daily)
                    report[f"stats_60_40_{p}"] = {"annual_return": round(b["Annual return"], 4),
                                                  "volatility": round(b["Annual volatility"], 4),
                                                  "sharpe": round(b["Sharpe ratio"], 2),
                                                  "max_drawdown": round(b["Max drawdown"], 4)}
            if stats is not None:
                report[f"stats_{p}"] = {"annual_return": round(stats.annual_return, 4),
                                        "volatility": round(stats.volatility, 4), "sharpe": round(stats.sharpe, 2),
                                        "max_drawdown": round(stats.max_drawdown, 4)}
        bench, crises = self.benchmark_comparison(), self.stress_tests()
        if bench is not None:
            report["backtests_2007_on_example_clients_and_benchmarks"] = bench.round(4).astype(str).to_dict(orient="index")
        if crises is not None:
            report["crisis_returns_example_clients_and_benchmarks"] = crises.round(4).to_dict(orient="index")
        report["note"] = ("The account is a demo: the client's money run by the manager since 2024, a real backtest "
                          "scaled to today's value. Backtests are past results, not forecasts.")
        return report

    # ---- Realized (the demo account) ----
    def value(self) -> PortfolioValue | None:
        f = self._figures()
        if f is None:
            return None
        a = f.account
        return PortfolioValue(value=float(a.values.iloc[-1]), as_of=a.values.index[-1].date(),
                              returns={p: acc.period_return(a, p) for p in PERIODS})

    def performance(self, period: str) -> PerformanceHistory | None:
        f = self._figures()
        if f is None:
            return None
        a = f.account
        start = acc.period_start(a.returns.index, period)
        bench = a.fund_returns.loc[start:, list(BENCHMARK)].fillna(0.0) @ pd.Series(BENCHMARK)
        return PerformanceHistory(cumulative=(1 + a.returns.loc[start:]).cumprod() - 1,
                                  benchmark=(1 + bench).cumprod() - 1, benchmark_name="60/40")

    def realized_stats(self, period: str) -> RealizedStats | None:
        f = self._figures()
        if f is None:
            return None
        r = f.account.returns.loc[acc.period_start(f.account.returns.index, period):]
        if len(r) < 2:
            return None
        s = performance_summary(r)
        return RealizedStats(annual_return=s["Annual return"], volatility=s["Annual volatility"],
                             sharpe=s["Sharpe ratio"], max_drawdown=s["Max drawdown"])

    def holdings(self) -> list[Holding]:
        f = self._figures()
        if f is None:
            return []
        u, a = _market()["universe"], f.account
        value, since = float(a.values.iloc[-1]), acc.holding_returns(a)
        return [Holding(ticker=t, name=u.loc[t, "name"], asset_class=u.loc[t, "bucket"], category=u.loc[t, "category"],
                        weight=float(w), value=float(w) * value, realized_return=float(since[t]))
                for t, w in a.weights.sort_values(ascending=False).items()]

    def exposure(self, by: str) -> Exposure | None:
        f = self._figures()
        if f is None:
            return None
        column = "bucket" if by == "asset_class" else by
        groups = f.account.weights.groupby(_market()["universe"].loc[f.account.weights.index, column]).sum()
        return Exposure(by=by, slices=tuple(Slice(label=k, weight=float(w)) for k, w in groups.items()))

    # ---- Expected ----
    def frontier(self) -> EfficientFrontier | None:
        f = self._figures()
        if f is None:
            return None
        return EfficientFrontier(volatility=tuple(f.frontier["volatility"]),
                                 expected_return=tuple(f.frontier["expected_return"]),
                                 current=_rr(f.current_rr), optimal=_rr(f.target_rr), risk_free_rate=f.risk_free)

    def optimization(self, intake: dict) -> Optimization | None:
        f = self._figures()
        if f is None:
            return None
        return Optimization(current_weights=f.account.weights, target_weights=f.target, current=_rr(f.current_rr),
                            optimized=_rr(f.target_rr), frontier=self.frontier(), explanation=tuple(f.explanation))

    def projection(self, intake: dict, years: int) -> GrowthProjection | None:
        f = self._figures()
        if f is None or years not in f.projections:
            return None
        p = f.projections[years]
        this_year = date.today().year
        return GrowthProjection(years=tuple(this_year + k for k in p["years"]), median=tuple(p["median"]),
                                lower=tuple(p["lower"]), upper=tuple(p["upper"]), likelihood=p["likelihood"],
                                annual_return=p["median_return"])

    def goal_outlook(self, intake: dict) -> list[GoalOutlook]:
        f = self._figures()
        return [] if f is None else [GoalOutlook(name=n, probability=p) for n, p in f.goals]

    # ---- Proposals, evidence and analysis ----
    def proposed_trades(self) -> list[ProposedTrade]:
        """The trades the manager would make: today's if a review, shock or drift rebalance is
        due, otherwise a preview of the next scheduled review (the reason says which)."""
        f = self._figures()
        if f is None:
            return []
        reason = acc.review_due(f.account)
        target = f.account.target if reason == acc.DRIFT else f.target
        if reason is None:  # nothing due today: preview what the next scheduled review would do
            days = acc.MANAGER["rebalance_every"] - 1 - f.account.trading_days_since_review
            reason = f"next quarterly review, in {days} trading days"
        u = _market()["universe"]
        table = acc.proposed_trades(f.account.weights, target, reason)
        return [ProposedTrade(ticker=t, name=u.loc[t, "name"], current_weight=float(r["current"]),
                              target_weight=float(r["target"]), reason=r["reason"]) for t, r in table.iterrows()]

    def benchmark_comparison(self) -> pd.DataFrame | None:
        df = _results("summary_from_2007.csv")
        if df is None:
            return None
        df = _strategy_rows(df, "Strategy").set_index("Strategy")
        out = df[["Annual return", "Annual volatility"]].copy()
        out["Sharpe ratio"] = df["Sharpe ratio"].map(lambda x: f"{x:.2f}")  # a ratio, not a percentage
        out["Max drawdown"] = df["Max drawdown"]
        return out

    def stress_tests(self) -> pd.DataFrame | None:
        df = _results("crises.csv")
        if df is None:
            return None
        df = _strategy_rows(df, "Strategy")
        table = df.pivot(index="Strategy", columns="Crisis", values="Crisis return")
        table = table[sorted(table.columns)]  # 2008, 2020, 2022
        return table.reindex(list(dict.fromkeys(df["Strategy"])))

    def rate_sensitivity(self) -> pd.DataFrame | None:
        f = self._figures()
        if f is None:
            return None
        return pd.DataFrame({"Portfolio impact": f.scenarios}).rename_axis("Scenario")

    def assessment(self) -> Assessment | None:
        f = self._figures()
        if f is None:
            return None
        u = _market()["universe"]
        mix = f.target.groupby(u.loc[f.target.index, "bucket"]).sum()
        parts = ", ".join(f"{mix.get(b, 0):.0%} {label}" for b, label in
                          (("equity", "stocks"), ("bonds", "bonds"), ("real_assets", "real assets")) if mix.get(b, 0) > 0)
        headline = (f"The manager recommends {parts} across {len(f.target)} funds: an expected return of "
                    f"{f.target_rr['expected_return']:.1%} a year with volatility of {f.target_rr['volatility']:.1%}.")
        return Assessment(headline=headline, detail=" ".join(f.explanation), source="model")
