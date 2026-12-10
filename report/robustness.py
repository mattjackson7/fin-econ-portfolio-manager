"""Does each design choice matter, and do the results depend on the exact policy numbers?

Runs every example client under the full design and under variants that change one thing:
    Part 1 (does each choice earn its place?): switch one piece of the design off.
    Part 2 (are the policy numbers fragile?): move one policy number up or down.
All runs use the shock-aware setting and start in 2008 (the 3-year estimation window needs
three years of gold and real-estate data, which exist from late 2007).

Run from the repo root (long: about 1.5 hours on a 2-core Codespace; run it in the background):
    python3 report/robustness.py
Writes report/results/robustness_runs.csv (every run) and robustness.md (the tables).
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from models.clients import EXAMPLE_INDIVIDUALS, EXAMPLE_INSTITUTIONS  # noqa: E402
from models.estimation import daily_returns  # noqa: E402
from models.evaluate import run_backtests, summary_table, to_markdown  # noqa: E402
from models.metrics import tbill_returns  # noqa: E402
from models.portfolio import REFERENCE_MIX, PortfolioSettings, make_client_strategy  # noqa: E402
from models.spec import EQUITY_CAP_LONG, EQUITY_CAP_SHORT, equity_cap, profile_to_spec  # noqa: E402
from models.universe import PRICES_FILE, load_universe, mark_duplicates  # noqa: E402

OUT = ROOT / "report" / "results"
START = "2008-01-01"
BASE = {"lookback": 504, "cost_bps": 5.0, "rebalance_every": 63, "drift_threshold": 0.05, "shock_threshold": 0.10}
SEP = " | "
METRICS = ["Annual return", "Annual volatility", "Sharpe ratio", "Max drawdown", "Turnover per year", "Funds held (avg)"]
PCT = ("Annual return", "Annual volatility", "Max drawdown", "Turnover per year",
       "Return vs full design", "Volatility vs full design", "Drawdown vs full design")


def no_equity_cap(spec):
    """Takes a spec; returns a copy with equity allowed up to 100% (no horizon rule)."""
    lo, _ = spec.bucket_bounds.get("equity", (0.0, 1.0))
    return replace(spec, bucket_bounds={**spec.bucket_bounds, "equity": (lo, 1.0)})


def cap_line(short, long):
    """Takes caps at horizon 0 and 30+ years; returns a function that redraws a spec's equity cap."""
    def change(spec):
        hz = spec.stats.get("horizon_years", float("inf"))
        lo, hi = spec.bucket_bounds.get("equity", (0.0, 1.0))
        if hi >= 1.0:  # no horizon cap on this client (e.g. set by a policy range): leave it
            return spec
        return replace(spec, bucket_bounds={**spec.bucket_bounds, "equity": (lo, equity_cap(hz, short, long))})
    return change


def _shift_mix(mix: dict, change: float) -> dict:
    """Moves `change` of the reference portfolio from bonds into equity (negative: the other way)."""
    out = dict(mix)
    out["equity"] = round(mix["equity"] + change, 4)
    out["bonds"] = round(mix["bonds"] - change, 4)
    return out


def _mix_label(mix: dict) -> str:
    """E.g. {"equity": 0.6, "bonds": 0.34, "real_assets": 0.05, "crypto": 0.01} -> "60/34/5/1"."""
    return "/".join(f"{100 * mix[k]:.0f}" for k in ("equity", "bonds", "real_assets", "crypto") if k in mix)


def variants(universe, prices):
    """Takes the universe and prices; returns {variant name: options}, where options may set
    settings (PortfolioSettings), spec (a function changing each client's spec), universe,
    and walk_forward options. Each variant changes exactly one thing from the full design."""
    def dup_universe(threshold):
        u = mark_duplicates(universe.reset_index(), prices, threshold=threshold).set_index("ticker")
        u["duplicate_of"] = u["duplicate_of"].fillna("")
        return u

    s = PortfolioSettings
    # the policy numbers moved 10 points down and up from the design, whatever the design is
    lower = (max(EQUITY_CAP_SHORT - 0.10, 0.0), EQUITY_CAP_LONG - 0.10)
    higher = (EQUITY_CAP_SHORT + 0.10, min(EQUITY_CAP_LONG + 0.10, 1.0))
    cautious = _shift_mix(REFERENCE_MIX, -0.20)
    bold = _shift_mix(REFERENCE_MIX, +0.20)
    return {
        "Full design": {},
        # Part 1: switch one design choice off
        "Historical average returns (no equilibrium)": {"settings": s(expected_returns="historical")},
        "No covariance shrinkage": {"settings": s(shrink=False)},
        "Duplicate funds kept": {"settings": s(skip_duplicates=False)},
        "No 2% minimum position": {"settings": s(min_position=0.0)},
        "No horizon-based equity cap": {"spec": no_equity_cap},
        # Part 2: move one policy number
        f"Equity cap line {lower[0]:.0%}->{lower[1]:.0%} (design {EQUITY_CAP_SHORT:.0%}->{EQUITY_CAP_LONG:.0%})":
            {"spec": cap_line(*lower)},
        f"Equity cap line {higher[0]:.0%}->{higher[1]:.0%}": {"spec": cap_line(*higher)},
        f"Reference portfolio {_mix_label(cautious)} (design {_mix_label(REFERENCE_MIX)})": {"settings": s(reference_mix=cautious)},
        f"Reference portfolio {_mix_label(bold)}": {"settings": s(reference_mix=bold)},
        "Estimation window 1 year (design 2)": {"walk": {"lookback": 252}},
        "Estimation window 3 years": {"walk": {"lookback": 756}},
        "Trading cost 20 bp (design 5)": {"walk": {"cost_bps": 20.0}},
        "Duplicate threshold 0.98 (design 0.99)": {"universe": dup_universe(0.98)},
        "Duplicate threshold 0.995": {"universe": dup_universe(0.995)},
        "Minimum position 5% (design 2%)": {"settings": s(min_position=0.05)},
    }


def main() -> None:
    t0 = time.time()
    universe = load_universe()
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
    returns = daily_returns(prices)  # all funds: the "duplicates kept" variants need them
    profiles = EXAMPLE_INDIVIDUALS + EXAMPLE_INSTITUTIONS
    names = [p.name for p in profiles]

    all_variants = variants(universe, prices)
    strategies = {}
    for vname, opt in all_variants.items():
        u = opt.get("universe", universe)
        for p in profiles:
            spec = profile_to_spec(p)
            if "spec" in opt:
                spec = opt["spec"](spec)
            strat = make_client_strategy(u, spec, opt.get("settings", PortfolioSettings()))
            strategies[vname + SEP + p.name] = (strat, {**BASE, **opt.get("walk", {})})
    print(f"Running {len(strategies)} backtests ({len(all_variants)} variants x {len(profiles)} clients) from {START}...")
    results = run_backtests(returns, strategies, start=START)

    runs = summary_table(results, risk_free=tbill_returns(returns))  # Sharpe against actual T-bills
    runs.index = pd.MultiIndex.from_tuples([tuple(i.split(SEP)) for i in runs.index], names=["Variant", "Client"])
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "robustness_runs.csv")

    # average over the five clients, and the change from the full design
    avg = runs[METRICS].groupby(level="Variant", sort=False).mean()
    full = avg.loc["Full design"]
    avg["Return vs full design"] = avg["Annual return"] - full["Annual return"]
    avg["Volatility vs full design"] = avg["Annual volatility"] - full["Annual volatility"]
    avg["Drawdown vs full design"] = avg["Max drawdown"] - full["Max drawdown"]

    # does each variant keep the clients in the same risk order as the full design?
    vol = runs["Annual volatility"].unstack("Client")[names]
    order = list(vol.loc["Full design"].sort_values().index)
    avg["Client risk order unchanged"] = [
        "yes" if list(vol.loc[v].sort_values().index) == order else "no" for v in avg.index]
    sharpe = runs["Sharpe ratio"].unstack("Client")[names].reindex(avg.index)

    part1 = list(avg.index[:6])
    part2 = ["Full design"] + list(avg.index[6:])
    md = [
        "# Robustness",
        "",
        f"Generated by `report/robustness.py`: every example client from {START[:4]} to "
        f"{returns.index.max().year}, shock-aware rebalancing, {BASE['cost_bps']:.0f} bp costs. Each row changes one "
        "thing from the full design. Averages are over the five clients.",
        "",
        "## Part 1: does each design choice earn its place?",
        "", to_markdown(avg.loc[part1], PCT), "",
        "## Part 2: are the results sensitive to the policy numbers?",
        "", to_markdown(avg.loc[part2], PCT), "",
        f"Client risk order in the full design, lowest volatility first: {', '.join(order)}.",
        "",
        "## Sharpe ratio by client",
        "", to_markdown(sharpe), "",
    ]
    (OUT / "robustness.md").write_text("\n".join(md))
    print(f"Wrote {OUT / 'robustness.md'} in {time.time() - t0:.0f}s")
    print(to_markdown(avg, PCT))


if __name__ == "__main__":
    main()
