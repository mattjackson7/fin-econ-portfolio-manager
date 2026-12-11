"""The connected data source: every figure the dashboard draws, computed by models/.

Implements the PortfolioSource methods (source.py) and returns the contracts in contracts.py.

Client-specific figures need a complete intake (services/profile.py); until then they return
None or an empty list and the pages show their empty states. The account is a demo account
(models/account.py): the amount the client entered, invested at the start of 2024 and run by
the manager since, so its value today is what that money would be worth now. Backtest tables come from report/results/.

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
from models import fx as fx_model
from models import personal
from models import risk_measures as rm
from models import shocks
from models.estimation import daily_returns, reference_weights
from models.frontier import (
    complete_portfolio, efficient_frontier, estimates, fund_points, min_variance_point, risk_return, risky, tangency,
)
from models.intake import is_complete, to_profile
from models.macro import estimate_sensitivities, load_macro, market_betas, scenario_betas, scenario_impact, standard_scenarios
from models.metrics import performance_summary, tbill_returns
from models.portfolio import (
    REFERENCE_MIX, InfeasibleSpec, build_portfolio, make_client_strategy, mix_words, usable_spec,
)
from models.projection import goal_probabilities, growth_projection, nominal_amount, real_return, simulate
from models.policy_rule import cash_rate_for_horizon
from models.rates import market_risk_free
from models.spec import profile_to_spec
from models.universe import PRICES_FILE, load_universe
from services import profile
from services.source import RF_OVERRIDE
from services.contracts import (
    HORIZONS, PERIODS, Assessment, CmlPlacement, DecisionChange, DecisionStep, DecisionTrail, EfficientFrontier, Exposure, FactorImpact, FundImpact, FundPoint, FxExposure,
    FundDetail, GoalChange, GoalOutlook, GrowthProjection, Holding, Optimization, PerformanceHistory, PortfolioValue,
    ProposedTrade, RealizedStats, RiskFreeRate, RiskMeasures, RiskReturn, ScenarioOutcome, Slice, TailRisk,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "report" / "results"
LINKS_FILE = ROOT / "data" / "fund_links.csv"  # each fund's official fact page (issuer website)
WINDOW = 504  # two years of daily returns, as in the backtests
BENCHMARK = {"SPY": 0.6, "AGG": 0.4}  # the 60/40 line drawn beside realized performance
SHOCK_AWARE = " (shock-aware)"
SCENARIO_YEARS = 10  # projections drawn beside a shock


def available() -> bool:
    """True when the data files the models need are present."""
    return PRICES_FILE.exists() and (ROOT / "data" / "macro.csv").exists()


@st.cache_resource(show_spinner=False)
def _market() -> dict:
    """Loads the data every client shares: universe, prices, returns, macro and market sensitivities."""
    universe = load_universe()
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    returns = daily_returns(prices)
    macro = load_macro()
    betas = scenario_betas(estimate_sensitivities(prices, macro), universe, market_betas(prices))
    factors = fx_model.load_factors() if fx_model.FACTORS_FILE.exists() else None
    shock_betas = shocks.market_betas(prices, factors) if factors is not None else None
    return {"universe": universe, "prices": prices, "returns": returns, "betas": betas, "factors": factors,
            "shock_betas": shock_betas}


@st.cache_resource(show_spinner=False)
def _links() -> pd.DataFrame:
    """ticker -> issuer, url (data/fund_links.csv); empty if the file is missing."""
    if not LINKS_FILE.exists():
        return pd.DataFrame(columns=["issuer", "url"])
    return pd.read_csv(LINKS_FILE, index_col="ticker")


@st.cache_resource(show_spinner=False, ttl=24 * 3600)
def _market_rate():
    """Today's 3-month Treasury bill yield (FRED), checked once a day; the saved rate if offline."""
    return market_risk_free()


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
    est: object  # frontier.Estimates: the optimizer's expected returns and covariance
    min_var: dict  # the least risky portfolio within the client's limits
    funds: pd.DataFrame  # each eligible fund's volatility and expected return
    plan: dict  # inputs for projections: wealth, goals, age, savings
    trace: list  # why the target is what it is: the decision steps (models/spec.py, build_portfolio)
    unused: list  # answers that don't change the mix, and why
    risk_aversion: float  # the client's lambda (for the complete portfolio on the CML)


@st.cache_data(show_spinner="Running the portfolio model...", max_entries=20)
def _client(intake_json: str, risk_free: float) -> ClientFigures:
    """Takes the client's answers (as JSON, so they can key the cache) and the market cash rate;
    returns every figure."""
    m = _market()
    universe, returns = m["universe"], m["returns"]
    answers = json.loads(intake_json)
    prof = to_profile(answers, universe)
    spec = usable_spec(profile_to_spec(prof), universe, returns.iloc[-WINDOW:])

    account = acc.simulate_account(returns, make_client_strategy(universe, spec), prof.wealth)
    window = returns.iloc[-WINDOW:]
    # No warm start: the target depends only on the answers and the data, so it is the same every time and
    # matches what the assistant's what-ifs build (models/whatif.build_plan).
    result = build_portfolio(window, universe, spec)
    est = estimates(window, universe, spec, risk_free)
    current_rr, target_rr = risk_return(account.weights, est), risk_return(result.weights, est)
    # The textbook frontier: risky assets only. T-bill funds are the risk-free asset (the CML's start).
    est_risky = risky(est)
    min_var = min_variance_point(est_risky, spec)
    frontier = efficient_frontier(est_risky, spec)
    # The minimum-variance portfolio is a frontier point (the frontier is otherwise sampled at a grid of risk
    # aversions); so is the optimized portfolio when it holds no T-bills (with T-bills it sits on the CML).
    cash = est.funds.index[est.funds["category"] == "cash_like"]
    on_frontier = [min_var] + ([target_rr] if result.weights.reindex(cash).fillna(0.0).sum() < 1e-4 else [])
    frontier = pd.concat([pd.DataFrame([{k: p[k] for k in ("volatility", "expected_return")}
                                        for p in on_frontier]), frontier])
    frontier = frontier.sort_values("volatility").drop_duplicates()
    frontier = frontier[frontier["expected_return"].cummax() == frontier["expected_return"]].reset_index(drop=True)

    savings_years = max((prof.savings_until_age or prof.age) - prof.age, 0)
    # Projections run for years, so cash earns the Fed project's rule rate averaged over the client's
    # horizon (models/policy_rule.py), not today's T-bill yield; the excess return stays the same.
    cash = cash_rate_for_horizon(spec.stats.get("horizon_years", 20), fallback=risk_free)
    # Every forward-looking figure (goal chances, projections, the Scenarios page's "before", the assistant's
    # what-ifs) is planned on ONE portfolio: the target, the portfolio the manager recommends and rebalances to.
    # The demo account's drifted holdings are shown as such, never used to plan. Same inputs as
    # models/whatif.build_plan, so the assistant's what-if baseline gives exactly these chances.
    # Dividends paid out instead of reinvested (optional choice) leave the account, so it grows more slowly.
    payout = 0.0 if prof.reinvest_dividends else personal.payout_yield(result.weights, universe)
    long_run_return = cash + target_rr["expected_return"] - risk_free - payout
    sim = simulate(prof.wealth, prof.goals, prof.age, real_return(long_run_return),
                   target_rr["volatility"], max(HORIZONS), prof.annual_savings, savings_years)
    scenarios = {name: scenario_impact(m["betas"], account.weights, shock)["portfolio"]
                 for name, shock in standard_scenarios().items()}
    return ClientFigures(
        account=account, target=result.weights, explanation=result.explanation, current_rr=current_rr,
        target_rr=target_rr, frontier=frontier, risk_free=risk_free,
        projections={h: growth_projection(sim, h) for h in HORIZONS}, goals=goal_probabilities(sim),
        scenarios=scenarios, est=est, min_var=min_var, funds=fund_points(est), risk_aversion=spec.risk_aversion,
        plan={"wealth": prof.wealth, "goals": prof.goals, "age": prof.age, "savings": prof.annual_savings,
              "savings_years": savings_years, "long_run_cash_rate": cash,
              "long_run_expected_return": long_run_return, "payout_yield": payout},
        trace=result.trace, unused=result.unused,
    )


@st.cache_data(show_spinner=False, max_entries=20)
def _problem(intake_json: str, risk_free: float) -> str | None:
    """Takes the client's answers and the cash rate; builds their figures (cached in _client) and returns
    None, or a plain-English reason no portfolio could be built, so pages explain instead of crashing."""
    try:
        _client(intake_json, risk_free)
        return None
    except InfeasibleSpec as e:
        return (f"No portfolio meets all of these answers at once: {e} Loosen one of the limits on My Profile "
                "(ESG rating, investments to avoid, or the maximum in stocks).")
    except ValueError as e:
        return f"The model couldn't build a portfolio from these answers: {e}"


# Session keys for "what changed": the last portfolio whose explanation was shown, and the one before it.
TRAIL_SEEN, TRAIL_PREVIOUS = "trail_seen", "trail_previous"
NOT_DIFFED = {"optimizer"}  # its result is the mix, which is compared on its own


def _mix(weights: pd.Series) -> dict:
    """Takes weights by ticker; returns {asset class: share}."""
    u = _market()["universe"]
    return {k: float(v) for k, v in weights.groupby(u.loc[weights.index, "bucket"]).sum().items()}


def _slices(mix: dict) -> tuple:
    order = ("equity", "bonds", "real_assets", "crypto")
    return tuple(Slice(label=b, weight=mix.get(b, 0.0)) for b in order if mix.get(b, 0.0) >= 0.005)


def trail_changes(before: list, after: list) -> tuple:
    """Takes two decision traces (lists of step dicts); returns a DecisionChange for each step whose
    result differs, appeared or disappeared (the optimizer's step is left out: compare the mix instead)."""
    old = {s["key"]: s for s in before if s["key"] not in NOT_DIFFED}
    new = {s["key"]: s for s in after if s["key"] not in NOT_DIFFED}
    out = []
    for k, s in new.items():
        if k not in old:
            out.append(DecisionChange(step=s["step"], before=None, after=s["value"], detail=s["detail"], key=k))
        elif old[k]["value"] != s["value"]:
            out.append(DecisionChange(step=s["step"], before=old[k]["value"], after=s["value"], detail=s["detail"],
                                       key=k))
    out += [DecisionChange(step=s["step"], before=s["value"], after=None, key=k) for k, s in old.items() if k not in new]
    return tuple(out)


def _projection(p: dict, start_year: int) -> GrowthProjection:
    return GrowthProjection(years=tuple(start_year + k for k in p["years"]), median=tuple(p["median"]),
                            lower=tuple(p["lower"]), upper=tuple(p["upper"]), likelihood=p["likelihood"],
                            annual_return=p["median_return"])


@st.cache_data(show_spinner=False, max_entries=60)
def _risk(intake_json: str, risk_free: float, confidence: float, horizon_days: int) -> dict:
    """VaR and expected shortfall of the current and optimized portfolios."""
    f, returns = _client(intake_json, risk_free), _market()["returns"]
    mu = f.est.risk_free + f.est.excess_returns
    out = {}
    for name, w in (("current", f.account.weights), ("optimized", f.target)):
        h = rm.historical(w, returns, confidence, horizon_days)
        p = rm.parametric(w, mu, f.est.cov, confidence, horizon_days)
        out[name] = (h, TailRisk(var=h.var, es=h.es, var_parametric=p.var, es_parametric=p.es))
    return out


@st.cache_data(show_spinner=False, max_entries=20)
def _fx(intake_json: str, risk_free: float, which: str) -> dict:
    f, m = _client(intake_json, risk_free), _market()
    w = f.account.weights if which == "current" else f.target
    return fx_model.exposure(w, m["prices"], m["factors"]["dollar"], m["universe"])


@st.cache_data(show_spinner="Running the scenario...", max_entries=60)
def _scenario(intake_json: str, risk_free: float, preset: str | None, shock_json: str, co_move: bool,
              which: str) -> ScenarioOutcome:
    """A shock applied to a copy of the current or optimized portfolio, with projections and goal
    chances before and after. Nothing about the client is changed."""
    f, m = _client(intake_json, risk_free), _market()
    u = m["universe"]
    w = f.account.weights if which == "current" else f.target
    rr = f.current_rr if which == "current" else f.target_rr
    r = shocks.run(w, preset, json.loads(shock_json), macro_betas=m["betas"], mb=m["shock_betas"],
                   prices=m["prices"], universe=u, factors=m["factors"], co_move=co_move)
    value = float(f.account.values.iloc[-1])
    plan = f.plan
    # The optimized portfolio is planned exactly as everywhere else (same return, payout, seed and paths), so
    # its "before" chances are the ones the assistant and My Profile show.
    payout = plan["payout_yield"] if which == "optimized" else (
        0.0 if not plan["payout_yield"] else personal.payout_yield(w, u))
    args = dict(goals=plan["goals"], age=plan["age"], expected_return=real_return(
                    plan["long_run_cash_rate"] + rr["expected_return"] - f.risk_free - payout),
                volatility=rr["volatility"], years=max(HORIZONS), annual_savings=plan["savings"],
                savings_years=plan["savings_years"])
    # Goal chances are planned from the amount the client has today (as everywhere else), not the demo
    # account's grown value; the shock's dollar effect is on the account.
    base, hit = simulate(plan["wealth"], **args), simulate(plan["wealth"] * (1 + r.impact), **args)
    year = date.today().year
    before, after = dict(goal_probabilities(base)), dict(goal_probabilities(hit))
    given = set(shocks.clean_shock(shocks.PRESETS[preset].shock if preset else json.loads(shock_json)))
    given |= {"credit"} if "credit_spread" in given else set()
    factors = []
    for k, c in r.by_factor.sort_values(key=abs, ascending=False).items():
        if abs(c) < 0.0005:
            continue
        mv = r.moves.get(k, 0.0)
        text = (f"{mv:+.2f} pts" if k in shocks.MACRO_FACTORS else f"{mv:+.1%}").replace("-", "−")
        label = shocks.LABELS.get(k, k)
        factors.append(FactorImpact(label=label[0].upper() + label[1:], move=text, contribution=float(c),
                                    implied=k in shocks.MARKET_FACTORS and k not in given))
    funds = tuple(FundImpact(ticker=t, name=str(u.loc[t, "name"]) if t in u.index else t, weight=float(row["weight"]),
                             fund_return=float(row["fund_return"]), contribution=float(row["contribution"]))
                  for t, row in r.by_fund.sort_values("contribution").iterrows())
    return ScenarioOutcome(
        name=r.name, description=r.description, portfolio=which, impact=r.impact, value_before=value, funds=funds,
        factors=tuple(factors), explanation=tuple(r.explanation), kind=r.kind,
        history=f.account.values.copy(),
        base=_projection(growth_projection(base, SCENARIO_YEARS), year),
        shocked=_projection(growth_projection(hit, SCENARIO_YEARS), year),
        goals=tuple(GoalChange(n, before[n], after[n]) for n in before),
    )


def _rr(d: dict, risk_free: float) -> RiskReturn:
    """A portfolio's expected return and volatility, with its Sharpe ratio at the given risk-free rate."""
    vol = d["volatility"]
    return RiskReturn(expected_return=d["expected_return"], volatility=vol,
                      sharpe=(d["expected_return"] - risk_free) / vol if vol > 0 else None)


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
        key = self._key()
        if key is None or _problem(key, _market_rate().rate):
            return None
        return _client(key, _market_rate().rate)

    def problem(self) -> str | None:
        """Why no portfolio could be built from a complete set of answers (None if it was, or if the
        answers aren't complete yet)."""
        key = self._key()
        return None if key is None else _problem(key, _market_rate().rate)

    def decision_trail(self) -> DecisionTrail | None:
        """Why the target portfolio is what it is. Also remembers it as the last portfolio explained, so
        that after the client changes an answer the next call can say what changed and why."""
        f = self._figures()
        if f is None:
            return None
        key, mix = self._key(), _mix(f.target)
        state = st.session_state
        seen = state.get(TRAIL_SEEN)
        if seen is None or seen["key"] != key:
            if seen is not None:
                state[TRAIL_PREVIOUS] = seen
            state[TRAIL_SEEN] = {"key": key, "mix": mix, "trace": f.trace}
        previous = state.get(TRAIL_PREVIOUS)
        if previous is not None and previous["key"] == key:
            previous = None
        u = _market()["universe"]
        return DecisionTrail(
            steps=tuple(DecisionStep(**s) for s in f.trace),
            mix=_slices(mix),
            top=tuple((t, str(u.loc[t, "name"]), float(w)) for t, w in f.target.sort_values(ascending=False).items()),
            unused=tuple(f.unused),
            changes=trail_changes(previous["trace"], f.trace) if previous else (),
            mix_before=_slices(previous["mix"]) if previous else None,
        )

    def _key(self) -> str | None:
        answers = profile.intake()
        return json.dumps(answers, sort_keys=True, default=str) if is_complete(answers) else None

    def whatif_context(self):
        """For what-if questions: (universe, recent daily returns, cash rate)."""
        m = _market()
        return m["universe"], m["returns"].iloc[-WINDOW:], _market_rate().rate

    # ---- Risk-free rate ----
    def risk_free(self) -> RiskFreeRate:
        """The rate in use: the client's override if they set one on Optimize, else today's T-bill yield."""
        market = _market_rate()
        override = st.session_state.get(RF_OVERRIDE)
        rate = float(override) if isinstance(override, (int, float)) else market.rate
        return RiskFreeRate(rate=rate, market_rate=market.rate, as_of=market.as_of, source=market.source,
                            live=market.live, overridden=isinstance(override, (int, float)))

    # ---- Risk, currency and scenarios ----
    def risk_measures(self, confidence: float, horizon_days: int) -> RiskMeasures | None:
        key = self._key()
        if key is None or self._figures() is None:
            return None
        out = _risk(key, _market_rate().rate, confidence, horizon_days)
        h = out["current"][0]
        label = next((k for k, v in rm.HORIZONS.items() if v == horizon_days), f"{horizon_days} days")
        return RiskMeasures(confidence=confidence, horizon_days=horizon_days, horizon_label=label,
                            value=self.value().value, current=out["current"][1], optimized=out["optimized"][1],
                            returns=h.returns, start=h.start, end=h.end, days=h.days, short_history=h.short_history)

    def fx_exposure(self, which: str = "current") -> FxExposure | None:
        key = self._key()
        if key is None or _market()["factors"] is None or self._figures() is None:
            return None
        e = _fx(key, _market_rate().rate, which)
        return FxExposure(currency_exposure=e["currency_exposure"], hedge_ratio=e["hedge_ratio"],
                          safe_haven_part=e["safe_haven_part"], foreign_share=e["foreign_share"],
                          volatility=e["volatility"], volatility_currency_hedged=e["volatility_currency_hedged"],
                          volatility_min_variance=e["volatility_min_variance"], as_of=e["as_of"], weeks=e["weeks"],
                          by_fund=tuple((t, float(r["weight"]), float(r["exposure"])) for t, r in e["by_fund"].iterrows()),
                          explanation=tuple(e["explanation"]))

    def scenario(self, preset: str | None = None, shock: dict | None = None, co_move: bool = True,
                 portfolio: str = "optimized") -> ScenarioOutcome | None:
        """A shock (a preset key from models/shocks.PRESETS, or a custom shock) applied to a copy of the
        optimized portfolio (the one the assistant presents; the default) or the demo account's current
        holdings. Returns None until the profile is complete."""
        key = self._key()
        if key is None or _market()["shock_betas"] is None or self._figures() is None:
            return None
        return _scenario(key, _market_rate().rate, preset, json.dumps(shocks.clean_shock(shock), sort_keys=True),
                         bool(co_move), "current" if portfolio == "current" else "optimized")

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
            if t in _links().index:
                info["fact_url"] = _links().loc[t, "url"]
            out.append(info)
        return out

    def fund_detail(self, ticker: str) -> FundDetail | None:
        """Facts about one fund, its official page, the client's weight and its last year of returns."""
        m = _market()
        u = m["universe"]
        t = (ticker or "").upper()
        if t not in u.index:
            return None
        r = u.loc[t]

        def num(col):
            v = r.get(col)
            return None if pd.isna(v) else float(v)

        prices = m["prices"][t].dropna() if t in m["prices"] else pd.Series(dtype=float)
        year = prices.loc[prices.index[-1] - pd.DateOffset(years=1):] if len(prices) else prices
        one_year = (year / year.iloc[0] - 1) if len(year) > 20 else None
        f = self._figures()
        links = _links()
        return FundDetail(
            ticker=t, name=str(r["name"]), issuer=links.loc[t, "issuer"] if t in links.index else None,
            asset_class=str(r["bucket"]), category=str(r["category"]), expense_ratio=num("expense_ratio"),
            esg_score=num("esg_score"), assets_millions=num("total_net_assets"),
            inception=None if pd.isna(r.get("inception_date")) else str(r["inception_date"]),
            morningstar=num("morningstar_rating"),
            client_weight=float(f.account.weights.get(t, 0.0)) if f is not None else None,
            fact_url=links.loc[t, "url"] if t in links.index else None, one_year=one_year)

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
                    b = performance_summary(bench_daily, rf=tbill_returns(self._figures().account.fund_returns))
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
        report["note"] = ("The account is a demo: the client's amount invested in Jan 2024 and run by the manager "
                          "since, a real backtest. Backtests are past results, not forecasts.")
        return report

    # ---- Realized (the demo account) ----
    def value(self) -> PortfolioValue | None:
        f = self._figures()
        if f is None:
            return None
        a = f.account
        return PortfolioValue(value=float(a.values.iloc[-1]), as_of=a.values.index[-1].date(),
                              returns={p: acc.period_return(a, p) for p in PERIODS}, invested=f.plan["wealth"])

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
        # Against the T-bill return actually earned each day over the period, not today's rate.
        s = performance_summary(r, rf=tbill_returns(f.account.fund_returns))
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
        """The frontier with the current, optimized, minimum-variance and tangency portfolios. Sharpe
        ratios and the capital market line use the risk-free rate in use (risk_free())."""
        f = self._figures()
        if f is None:
            return None
        rf = self.risk_free().rate
        tan = tangency(f.frontier, rf)
        split = complete_portfolio(f.target_rr, tan, rf, f.risk_aversion) if tan else None
        return EfficientFrontier(
            placement=None if split is None else CmlPlacement(
                y_star=split["y_star"], y=split["y"], on_cml=split["on_cml"], beyond=split["beyond"],
                sharpe=split["sharpe"], tangency_sharpe=split["tangency_sharpe"], risk_aversion=f.risk_aversion),
            volatility=tuple(f.frontier["volatility"]), expected_return=tuple(f.frontier["expected_return"]),
            current=_rr(f.current_rr, rf), optimal=_rr(f.target_rr, rf), risk_free_rate=rf,
            tangency=_rr(tan, rf) if tan else None, min_variance=_rr(f.min_var, rf),
            funds=tuple(FundPoint(t, float(r["volatility"]), float(r["expected_return"])) for t, r in f.funds.iterrows()))

    def optimization(self, intake: dict) -> Optimization | None:
        f = self._figures()
        if f is None:
            return None
        rf = self.risk_free().rate
        return Optimization(current_weights=f.account.weights, target_weights=f.target, current=_rr(f.current_rr, rf),
                            optimized=_rr(f.target_rr, rf), frontier=self.frontier(), explanation=tuple(f.explanation))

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
        """Each goal's chance on the plan, with the goal in today's dollars and in the dollars of the year it is
        paid (the chances are after inflation, so a goal is met only if it keeps its buying power)."""
        f = self._figures()
        if f is None:
            return []
        out, age, this_year = [], f.plan["age"], date.today().year
        for (name, p), g in zip(f.goals, f.plan["goals"]):
            years = max(float(g.start) - age, 0.0)
            out.append(GoalOutlook(name=name, probability=p, amount=float(g.amount), start_age=float(g.start),
                                   end_age=None if g.end is None else float(g.end), payments_per_year=g.payments_per_year,
                                   essential=g.essential, amount_then=nominal_amount(g.amount, years),
                                   year_paid=this_year + int(round(years))))
        return out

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
        parts = mix_words(mix, sep=", ")
        headline = (f"The manager recommends {parts} across {len(f.target)} funds: an expected return of "
                    f"{f.target_rr['expected_return']:.1%} a year with volatility of {f.target_rr['volatility']:.1%}.")
        return Assessment(headline=headline, detail=" ".join(f.explanation), source="model")
